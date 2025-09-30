#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Importing the relevant libraries

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
from sklearn.metrics import confusion_matrix
from torch.utils.data import Dataset
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,roc_auc_score,f1_score)
from torchvision.models import resnet18, ResNet18_Weights
import shap
import warnings
warnings.filterwarnings("ignore", message=".*normalize.*", category=FutureWarning)

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# In[2]:


#Loading data
directory = "/rds/projects/b/bowmanh-msc-project-group-2023to2024/"
scans = np.load(directory + "revised_stitched_ws_images_v5.npy")
demographics = pd.read_excel("/rds/projects/b/bowmanh-msc-project-group-2023to2024/Patients_CathyExport_processed_v5_MSc.xlsx", sheet_name="master_run")


# In[3]:


transform_image = transforms.Compose([transforms.ToPILImage(),
                                      transforms.Resize((256,256), antialias=True),
                                      transforms.Grayscale(3),
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.485, 0.456, 0.406),(0.229, 0.224, 0.225))
                                     ])
processed_images = []
for scan in (scans):
    scan_u8 = scan.astype(np.uint8) 
    img_transformed = transform_image(scan_u8)
    processed_images.append(img_transformed)

images_processed = torch.stack(processed_images)


# In[4]:


#Extracting the three tabular features and creating apahsic and non-aphasic labels for each patients

#getting the 3 tabular features and spoken picture description scores
demographics = demographics[:1072]
data_with_tabular = demographics[["NewGroups","Years between stroke and CAT","New left hemisphere lesion size","TPlusOneWeekSpeechScore","SpkPicDescTOTTS"]].copy()

#Creating apahsic and non aphasic labels
label = np.zeros(len(data_with_tabular))
for i in range (len(data_with_tabular)):
    if data_with_tabular.loc[i, "SpkPicDescTOTTS"] >= 60:
        label[i] = 0 #healthy
    else:
        label[i] = 1 #impaired

data_with_tabular["Label"] = label.astype(int)
data_with_tabular = data_with_tabular.fillna({'TPlusOneWeekSpeechScore': 1
                                             })

tabular_features_df = data_with_tabular[["Years between stroke and CAT","New left hemisphere lesion size","TPlusOneWeekSpeechScore"]].astype(np.float32)
tabular_features_tensor = torch.tensor(tabular_features_df.values)

labels = torch.tensor(label).float()


# In[5]:


class dataset_builder(Dataset):
    def __init__(self, images, tabular_features, labels):
        self.images = images
        self.tabular_features = tabular_features
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        Ximage = self.images[index]
        Xtabs = self.tabular_features[index]
        ylabel = self.labels[index]
        return Ximage, Xtabs, ylabel


# In[6]:


class fusion_model(nn.Module):
    def __init__(self):
        super().__init__()

        #defining the image stream
        self.image_stream = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  
        self.image_stream.fc = nn.Sequential(
            nn.Linear(512,256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        #defining the tabular stream
        self.tabular_stream = nn.Sequential(
            nn.Linear(3,64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(), 
        )

        #defining the fusion
        self.fusion = nn.Sequential(
            nn.Linear(384,64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64,1)
        )

    def forward(self, image, tabular):
        img_process = self.image_stream(image)

        tabular_process = self.tabular_stream(tabular)

        concat_vector = torch.cat([img_process, tabular_process], dim=1)

        output = self.fusion(concat_vector)

        return output


# In[7]:


group_indices = {}

for i in range(1,6):
    group_indices[i] = data_with_tabular.index[data_with_tabular["NewGroups"] == i].tolist()


# In[8]:


def fusion_predict(feature_vec):
    feature_vec = torch.from_numpy(np.asarray(feature_vec, dtype=np.float32)).to(device)

    model.eval()
    with torch.no_grad():
        logits = model.fusion(feature_vec).squeeze(1)

    return logits.detach().cpu().numpy()


# In[9]:


groups = list(group_indices.keys())
epochs = 200

all_folds_results = []
best_per_fold = {'Fold': [],
                 'Best Epoch': [],
                 'Best Validation Loss': [],
                }

avg_shap_vals = []
shap_results_unequal = []
shap_results_equal = []

fold = 0

#Outer loop
for test_group in groups:
    remaining_groups = []

    #inner loop
    for g in groups:
        if g != test_group:
            remaining_groups.append(g)

    for validation_group in remaining_groups:
        train_groups = []

        for g in remaining_groups:
            if g != validation_group:
                train_groups.append(g)

        train_idx = []
        for g in train_groups:
            train_idx += group_indices[g]
        test_idx = group_indices[test_group]
        validation_idx = group_indices[validation_group]

        train_images = images_processed[train_idx]
        train_tabular = tabular_features_tensor[train_idx]
        train_labels = labels[train_idx]

        validation_images = images_processed[validation_idx]
        validation_tabular = tabular_features_tensor[validation_idx]
        validation_labels = labels[validation_idx]

        test_images = images_processed[test_idx]
        test_tabular = tabular_features_tensor[test_idx]
        test_labels = labels[test_idx]

        train_tabular_mean = train_tabular.mean(dim=0, keepdim=True)
        train_tabular_std = train_tabular.std(dim=0, unbiased=False, keepdim=True)

        train_tabular = (train_tabular - train_tabular_mean) / train_tabular_std
        validation_tabular = (validation_tabular - train_tabular_mean) / train_tabular_std
        test_tabular = (test_tabular - train_tabular_mean) / train_tabular_std

        train_data = dataset_builder(train_images, train_tabular, train_labels)
        validation_data = dataset_builder(validation_images, validation_tabular, validation_labels)
        test_data = dataset_builder(test_images, test_tabular,test_labels)

        train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
        validation_loader = DataLoader(validation_data, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

        model = fusion_model()
        model.to(device)

        #Defining what loss function we are going to use and how learnable parameters will be optimised (backpropogation)
        num_positive = (train_labels == 1).sum()
        num_negative = (train_labels == 0).sum()
        weighting = (num_negative/num_positive).item() #Calculates how much we should 'penalise' a misclassification of the underrepresented class
        loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weighting], device=device).float())

        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum = 0.9, weight_decay = 1e-4)

        fold_results = {'Test Group': test_group,
                        'Validation Group': validation_group,
                        'Training Groups': train_groups,
                        'Training Losses': [],
                        'Training Accuracies': [],
                        'Validation Losses': [],
                        'Validation Accuracies': [],
                        'Unbalanced Accuracy': [],
                        'Balanced Accuracy': [],
                        'AUC': [],
                        'F1 score': []
                       }

        best_validation_loss = float("inf")
        best_epoch = -1
        best_model = None
        fold+=1
        print("Fold:",fold, "\nTest group:", test_group, "\nValidation group",validation_group, "\nTraining groups:", train_groups)
        print()

        for epoch in range(epochs):
            epoch_correct = 0
            total_epoch_samples = 0
            training_epoch_loss = 0.0
            training_batches = 0

            #Training
            model.train()

            for (training_images, training_tabular, training_labels) in train_loader:
                training_images = training_images.to(device)
                training_tabular = training_tabular.to(device)
                training_labels = training_labels.to(device)

                train_batch_pred = model(training_images, training_tabular)
                pred_labels = (torch.sigmoid(train_batch_pred) >= 0.5).int()
                batch_correct = (pred_labels.squeeze() == training_labels.int()).sum()
                epoch_correct += batch_correct.item()
                total_epoch_samples += training_images.size(0)

                batch_loss = loss_function(train_batch_pred, training_labels.unsqueeze(1).float())
                training_epoch_loss += batch_loss.item()
                training_batches += 1

                optimizer.zero_grad() #clears previous graidents
                batch_loss.backward() #calculates new graidents
                optimizer.step() #updates weights

            training_accuracy = epoch_correct/total_epoch_samples
            fold_results['Training Accuracies'].append(training_accuracy)

            avg_train_loss = training_epoch_loss/training_batches
            fold_results['Training Losses'].append(avg_train_loss) 

            #Validation
            model.eval()

            epoch_val_correct = 0
            total_epoch_validation_samples = 0
            epoch_val_loss = 0.0
            val_batches = 0

            with torch.no_grad():
                for (validation_images, validation_tabular, validation_labels) in validation_loader:
                    validation_images = validation_images.to(device)
                    validation_tabular = validation_tabular.to(device)
                    validation_labels = validation_labels.to(device)

                    val_batch_pred = model(validation_images, validation_tabular)
                    val_pred_labels = (torch.sigmoid(val_batch_pred) >= 0.5).int()
                    val_batch_correct = (val_pred_labels.squeeze() == validation_labels.int()).sum()
                    epoch_val_correct += val_batch_correct.item()
                    total_epoch_validation_samples += validation_images.size(0)

                    batch_val_loss = loss_function(val_batch_pred, validation_labels.unsqueeze(1).float())
                    epoch_val_loss += batch_val_loss.item()
                    val_batches += 1

            validation_accuracy = epoch_val_correct/total_epoch_validation_samples
            fold_results['Validation Accuracies'].append(validation_accuracy)

            avg_val_loss = epoch_val_loss/val_batches
            fold_results['Validation Losses'].append(avg_val_loss)

            if avg_val_loss < best_validation_loss:
                best_validation_loss = avg_val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), 'model_weights.pth')

        best_per_fold['Fold'].append(fold)
        best_per_fold['Best Epoch'].append(best_epoch)
        best_per_fold['Best Validation Loss'].append(best_validation_loss)

        #Testing
        true_labels = []
        predicted_labels =[]
        predicted_probs = []

        model.load_state_dict(torch.load('model_weights.pth',map_location=device))
        model.eval()
        with torch.no_grad():
            for (testing_images, testing_tabular, testing_labels) in test_loader:
                testing_images = testing_images.to(device)
                testing_tabular = testing_tabular.to(device)
                testing_labels = testing_labels.to(device)

                true_labels.append(testing_labels)
                test_batch_pred = model(testing_images, testing_tabular)

                probs_batch = torch.sigmoid(test_batch_pred).squeeze()
                predicted_probs.append(probs_batch)

                pred_labels_batch = (probs_batch>=0.5).int()
                predicted_labels.append(pred_labels_batch)

        true_labels_np = torch.cat(true_labels).cpu().numpy()
        predicted_labels_np = torch.cat(predicted_labels).cpu().numpy()
        predicted_probs_np = torch.cat(predicted_probs).cpu().numpy()

        unbalanced_accuracy = accuracy_score(true_labels_np, predicted_labels_np)
        fold_results['Unbalanced Accuracy'].append(unbalanced_accuracy)

        balanced_accuracy = balanced_accuracy_score(true_labels_np, predicted_labels_np)
        fold_results['Balanced Accuracy'].append(balanced_accuracy)

        AUC = roc_auc_score(true_labels_np, predicted_probs_np)
        fold_results['AUC'].append(AUC)

        f1score = f1_score(true_labels_np, predicted_labels_np)
        fold_results['F1 score'].append(f1score)

        all_folds_results.append(fold_results)

        # XAI ------------------------------------------------------------------------------------------
        model.eval()
        with torch.no_grad():
            positions = np.random.choice(len(train_idx), size=32, replace=False)
            background_images = train_images[positions].to(device)
            background_tabular = train_tabular[positions].to(device)

            background_image_features = model.image_stream(background_images)
            background_tab_features = model.tabular_stream(background_tabular)
            background_concat = torch.cat([background_image_features, background_tab_features], dim=1)
            explainer = shap.DeepExplainer(model.fusion, background_concat)

        with torch.enable_grad():
            shap_values_list = []
            for (test_img_shap,test_tabular_shap,test_label_shap) in test_loader:
                test_img_shap = test_img_shap.to(device)
                test_tabular_shap = test_tabular_shap.to(device)

                img_features = model.image_stream(test_img_shap)
                tab_features = model.tabular_stream(test_tabular_shap)
                test_concat = torch.cat([img_features, tab_features], dim=1)
                test_concat = test_concat.detach().requires_grad_(True)

                shap_values = explainer.shap_values(test_concat)

                shap_values_list.append(shap_values)

        shap_values_all = np.concatenate(shap_values_list, axis=0)
        fold_avg_shap_values = np.mean(np.abs(shap_values_all), axis=0)
        avg_shap_vals.append(fold_avg_shap_values)

        img_shap = shap_values_all[:, :256]
        tab_shap = shap_values_all[:, 256:]

        img_contrib = np.sum(np.abs(img_shap), axis=1)
        tab_contrib = np.sum(np.abs(tab_shap), axis=1)
        combined_contrib = img_contrib+tab_contrib
        uneq_ratio = img_contrib/combined_contrib
        shap_results_unequal.append(uneq_ratio)

        avg_img_contrib = np.mean(np.abs(img_shap), axis=1)
        avg_tab_contrib = np.mean(np.abs(tab_shap), axis=1)
        combined_avg_contrib = avg_img_contrib+avg_tab_contrib
        eq_ratio = avg_img_contrib/combined_avg_contrib
        shap_results_equal.append(eq_ratio)

        print("Fold completed!")
        print("---------------")
        print()


# In[10]:


plt.plot(all_folds_results[0]['Training Accuracies'], label='Fold 1')
plt.plot(all_folds_results[1]['Training Accuracies'], label='Fold 2')
plt.plot(all_folds_results[2]['Training Accuracies'], label='Fold 3')
plt.plot(all_folds_results[3]['Training Accuracies'], label='Fold 4')
plt.plot(all_folds_results[4]['Training Accuracies'], label='Fold 5')

plt.title("Average Training Accuracy for the First 5 Folds")
plt.xlabel("Epoch")
plt.ylabel("Training Accuracy")
plt.legend()
plt.show()


# In[11]:


plt.plot(all_folds_results[0]['Training Losses'], label='Fold 1')
plt.plot(all_folds_results[1]['Training Losses'], label='Fold 2')
plt.plot(all_folds_results[2]['Training Losses'], label='Fold 3')
plt.plot(all_folds_results[3]['Training Losses'], label='Fold 4')
plt.plot(all_folds_results[4]['Training Losses'], label='Fold 5')


plt.title("Average Training Loss for the First 5 Folds")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.legend()
plt.show()


# In[12]:


plt.plot(all_folds_results[0]['Validation Accuracies'], label='Fold 1')
plt.plot(all_folds_results[1]['Validation Accuracies'], label='Fold 2')
plt.plot(all_folds_results[2]['Validation Accuracies'], label='Fold 3')
plt.plot(all_folds_results[3]['Validation Accuracies'], label='Fold 4')
plt.plot(all_folds_results[4]['Validation Accuracies'], label='Fold 5')

plt.title("Average Validation Accuracy for the First 5 Folds")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.show()


# In[13]:


plt.plot(all_folds_results[0]['Validation Losses'], label='Fold 1')
plt.plot(all_folds_results[1]['Validation Losses'], label='Fold 2')
plt.plot(all_folds_results[2]['Validation Losses'], label='Fold 3')
plt.plot(all_folds_results[3]['Validation Losses'], label='Fold 4')
plt.plot(all_folds_results[4]['Validation Losses'], label='Fold 5')

plt.title("Average Validation Loss for the First 5 Folds")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.legend()
plt.show()


# In[14]:


fold=1

for current_fold in all_folds_results:
    accuracy_values = current_fold['Training Accuracies']

    test_group = current_fold['Test Group']
    val_group = current_fold['Validation Group']
    train_groups = current_fold['Training Groups']

    labels = (f"Fold:{fold}\n"
              f"Test Group:{test_group} | "
              f"Validation Group:{val_group} | "
              f"Training Groups:{train_groups} | "
             )

    plt.plot(accuracy_values, label=labels)
    fold+=1

plt.title("Average Training Accuracy for All 20 Folds")
plt.xlabel("Epoch")
plt.ylabel("Training accuracy")
#plt.legend()
plt.show()


# In[15]:


fold=1

for current_fold in all_folds_results:
    loss_values = current_fold['Training Losses']

    test_group = current_fold['Test Group']
    val_group = current_fold['Validation Group']
    train_groups = current_fold['Training Groups']

    labels = (f"Fold:{fold}\n"
              f"Test Group:{test_group} | "
              f"Validation Group:{val_group} | "
              f"Training Groups:{train_groups} | "
             )

    plt.plot(loss_values, label=labels)
    fold+=1

plt.title("Average Training Loss for All 20 Folds")
plt.xlabel("Epoch")
plt.ylabel("Training Losses")
#plt.legend()
plt.show()


# In[16]:


fold=1

for current_fold in all_folds_results:
    val_accuracy_values = current_fold['Validation Accuracies']

    test_group = current_fold['Test Group']
    val_group = current_fold['Validation Group']
    train_groups = current_fold['Training Groups']

    labels = (f"Fold:{fold}\n"
              f"Test Group:{test_group} | "
              f"Validation Group:{val_group} | "
              f"Training Groups:{train_groups} | "
             )

    plt.plot(val_accuracy_values, label=labels)
    fold+=1

plt.title("Average Validation Accuracy for All 20 Folds")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracies")
#plt.legend()
plt.show()


# In[17]:


fold=1

for current_fold in all_folds_results:
    val_loss_values = current_fold['Validation Losses']

    test_group = current_fold['Test Group']
    val_group = current_fold['Validation Group']
    train_groups = current_fold['Training Groups']

    labels = (f"Fold:{fold}\n"
              f"Test Group:{test_group} | "
              f"Validation Group:{val_group} | "
              f"Training Groups:{train_groups} | "
             )

    plt.plot(val_loss_values, label=labels)
    fold+=1

plt.title("Validation Loss for All 20 Folds")
plt.xlabel("Epoch")
plt.ylabel("Validation Losses")
#plt.legend()
# plt.savefig('Vector.svg')
plt.show()


# In[18]:


all_folds_results_df = pd.DataFrame(all_folds_results)
all_folds_results_outputs = all_folds_results_df.copy()
all_folds_results_outputs = all_folds_results_outputs.loc[:,["Test Group", "Validation Group", "Training Groups", "Unbalanced Accuracy","Balanced Accuracy", "AUC", "F1 score"]]
folds=range(1,21)
all_folds_results_outputs.insert(0, "Folds", folds)
all_folds_results_outputs


# In[27]:


best_per_fold_df = pd.DataFrame(best_per_fold)
best_per_fold_df


# In[19]:


ub = all_folds_results_outputs['Unbalanced Accuracy']
ub_float = ub.str[0].astype('float')
ub_avg = np.mean(ub_float)


ba = all_folds_results_outputs['Balanced Accuracy']
ba_float = ba.str[0].astype('float')
ba_avg = np.mean(ba_float)

auc = all_folds_results_outputs['AUC']
auc_float = auc.str[0].astype('float')
auc_avg = np.mean(auc_float)

f1 = all_folds_results_outputs['F1 score']
f1_float = f1.str[0].astype('float')
f1_avg = np.mean(f1_float)

print("Unbalanced Accuracy Avg:", ub_avg,
      "\nBalanced Accuracy Avg:", ba_avg,
      "\nAUC Avg:", auc_avg,
      "\nF1 score Avg:", f1_avg)


# In[20]:


means = []
for i in range(len(shap_results_unequal)):
    current_mean = np.mean(shap_results_unequal[i])
    # current_mean = np.nanmean(shap_results[i])
    means.append(current_mean)

eq_means = []
for i in range(len(shap_results_equal)):
    current_mean = np.mean(shap_results_equal[i])
    # current_mean = np.nanmean(shap_results[i])
    eq_means.append(current_mean)



print("Average Scan Saliency Ratio Per Fold (UNEQUAL):",means)
print()
print("Overall/Across Fold Scan Saliency Ratio (UNEQUAL):",np.mean(means))
print()
print("------------------------")
print()
print("Average Scan Saliency Ratio Per Fold (EQUAL):",eq_means)
print()
print("Overall/Across Fold Scan Saliency Ratio (EQUAL):",np.mean(eq_means))


# In[21]:


avg_shap_vals_df = pd.DataFrame(avg_shap_vals)
overall_avg_shap = np.mean(avg_shap_vals_df, axis=0)
plt.figure(figsize=(14,6))
plt.bar(np.arange(len(overall_avg_shap)), overall_avg_shap)
plt.axvline(256, color = 'Red')
plt.xlabel('Features')
plt.ylabel('SHAP Value (Average)')
plt.title('Across-fold Average SHAP Values per Feature')
# plt.savefig('avg shap values plot.svg')
plt.show()


# In[22]:


mri_max = float(np.max(overall_avg_shap[:256]))
tab_max = float(np.max(overall_avg_shap[256:384]))

mri_idx = int(np.argmax(overall_avg_shap[:256]))              # 0..255
tab_idx = 256 + int(np.argmax(overall_avg_shap[256:384]))     # 256..383

print(f"MRI peak: {mri_max:.5f} at Feature {mri_idx}")
print(f"Tab peak: {tab_max:.5f} at Feature {tab_idx}")


# In[23]:


model.eval()
with torch.no_grad():
    feature_vecs_plot = []
    for(test_img_shap,test_tabular_shap,test_label_shap) in test_loader:
        test_img_shap = test_img_shap.to(device)
        test_tabular_shap = test_tabular_shap.to(device)

        img_features = model.image_stream(test_img_shap)
        tab_features = model.tabular_stream(test_tabular_shap)
        test_concat = torch.cat([img_features, tab_features], dim=1)
        feature_vecs_plot.append(test_concat.detach().cpu().numpy())

feature_vecs_all = np.concatenate(feature_vecs_plot, axis=0)

shap.summary_plot(shap_values_all,feature_vecs_all, show=False)
plt.title("SHAP Summary for Fold 20")
# plt.savefig('Vector.svg')


# In[24]:


model.eval()

image = test_data[84][0].to(device).unsqueeze(0)
tabular = test_data[84][1].to(device).unsqueeze(0)
target_layer = model.image_stream.layer4
feature_map = {}

def forward_hook(target_layer, inp, out):
    feature_map["A"] = out

attach_forward_hook = target_layer.register_forward_hook(forward_hook)

with torch.enable_grad():
    logit = model(image, tabular).squeeze()

FM = feature_map["A"]
attach_forward_hook.remove()

model.zero_grad()
FM.retain_grad()
logit.backward()
dA = FM.grad 

per_channel_weights = dA.mean(dim=(2, 3), keepdim=True)
multip = per_channel_weights*FM
weighted_sum = multip.sum(dim=1, keepdim=True)
cam_conv = torch.relu(weighted_sum)

resized_cam = F.interpolate(cam_conv, size=(256, 256), mode='bilinear', align_corners=False)
cam_normalised = resized_cam/resized_cam.max()
cam2d = cam_normalised.squeeze(0).squeeze(0)
cam_np = cam2d.detach().cpu().numpy()

means = torch.tensor([0.485, 0.456, 0.406], device=image.device).view(1, 3, 1, 1)
stds  = torch.tensor([0.229, 0.224, 0.225], device=image.device).view(1, 3, 1, 1)
image_unnorm = (image * stds + means).clamp(0, 1)
img_fix = image_unnorm.squeeze(0).permute(1,2,0)
img = img_fix.detach().cpu().numpy()


# In[25]:


print("True label:", true_labels_np[84],
      "\nPredicted label:",predicted_labels_np[84],
      "\nPredicted prob:",predicted_probs_np[84])


# In[38]:


# th = 0.2
# alpha = np.clip((cam_np - th) / (1 - th), 0, 1)

# plt.figure(figsize=(5,5))
# plt.imshow(img)
# plt.axis('off')
# plt.imshow(cam_np, cmap='jet', alpha=alpha)
# plt.title("GradCAM Output for Patient X: Fusion Model")
# plt.show()


#----------------------------------------------------------------------------
plt.figure(figsize=(5,5))
plt.imshow(img)
plt.axis('off')
plt.imshow(cam_np, cmap='jet', alpha=0.8)
plt.title("GradCAM Output for Patient 947: Fusion Model")
# plt.savefig('fusion model GradCAM.svg')
plt.show()


# In[40]:


fig, ax = plt.subplots(figsize=(6,6))
ax.imshow(img); ax.axis('off')
ax.imshow(cam_np, cmap='jet', alpha=0.8)
t = ax.set_title("GradCAM Output for Patient 947: Fusion Model", pad=8)

# fig.savefig("fusion model GradCAM.svg", bbox_inches="tight",
#             pad_inches=0.2, bbox_extra_artists=[t])

