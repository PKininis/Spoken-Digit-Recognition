import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from glob import glob
import seaborn as sns

import librosa
import librosa.display

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from tqdm import tqdm
import lib2

from hmmlearn.hmm import GMMHMM

from torch.utils.data import TensorDataset, DataLoader

from sklearn.base import BaseEstimator, ClassifierMixin
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from random import randrange

import torch
from torch.utils.data import Dataset
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence, pad_packed_sequence, pack_padded_sequence
from torch.utils.data import TensorDataset, DataLoader

from collections import defaultdict
from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.simplefilter(action="ignore", category=DeprecationWarning)
warnings.simplefilter(action = "ignore" , category=DeprecationWarning)
ignore_warnings(category=ConvergenceWarning)
warnings.filterwarnings('ignore')

my_data = lib2.data_parser('./pr_lab2_2020-21_data/digits')

#Signals

wavs = my_data[0]

mfccs = lib2.extract_features(wavs)

#Colorbar of an MFCC

plt.figure(figsize=(25, 10))
librosa.display.specshow(mfccs[52], x_axis = 'time', sr = 16000)
plt.colorbar(format = '%+2f')
plt.show()

# Calculation of the first and second derivatives for each MFCC.

delta = [librosa.feature.delta(i) for i in mfccs] # deltas
delta2 = [librosa.feature.delta(i, order=2) for i in mfccs] # deltas-deltas

# | STEP 4.

#indices for numbers 2 and 3

ones = [i for i, x in enumerate(my_data[2]) if x =='one']
eights = [i for i, x in enumerate(my_data[2]) if x =='eight']

a = []
b = []
c = []
d = []

for i in range(len(ones)):
    
    a.append(mfccs[ones[i]][:][:,0])
    b.append(mfccs[ones[i]][:][:,1])
    
for i in range(len(eights)):
    
    c.append(mfccs[eights[i]][:][:,0])
    d.append(mfccs[eights[i]][:][:,1])

temp_1 = np.union1d(a[0], a[1])
temp_2 = np.union1d(b[0], b[1])
temp_3 = np.union1d(c[0], c[1])
temp_4 = np.union1d(d[0], d[1])

for i in range(2, 15):
    
   ones_0 = np.union1d(temp_1, a[i])
   temp_1 = ones_0
   
   ones_1 = np.union1d(temp_2, b[i])
   temp_2 = ones_1
   
for i in range(2, 14): #eight has 14 characteristics
    
   eights_0 = np.union1d(temp_3, c[i])
   temp_3 = eights_0
   
   eights_1 = np.union1d(temp_4, d[i])
   temp_4 = eights_1

#first MFCC histogram

lower_bound = min(min(eights_0), min(ones_0))
upper_bound = max(max(eights_0), max(ones_0))

bins = np.linspace(lower_bound, upper_bound, 20)

plt.hist(ones_0, bins, alpha=0.5, label='one', color='blue')
plt.hist(eights_0, bins, alpha=0.5, label='eight', color='red')
plt.legend(loc='upper right')
plt.title('Histogram for the first MFCC for the digits 1 and 8')
plt.show()

#second MfCC histogram

lower_bound_2 = min(min(eights_1), min(ones_1))
upper_bound_2 = max(max(eights_1), max(ones_1))

bins = np.linspace(lower_bound_2, upper_bound_2, 20)

plt.hist(ones_1, bins, alpha=0.5, label='one', color='blue')
plt.hist(eights_1, bins, alpha=0.5, label='eight', color='red')
plt.legend(loc='upper right')
plt.title('Histogram for the second MFCC for the digits 1 and 8')
plt.show()

#That's about it as far as  the histograms are concerned
#Now let's extract mfscs.

mfscs = lib2.extract_features(wavs, mfcc = False)

# We extract the MFSCs for 2 utterances of n1 and n2 from 2 different speakers. We select digits 2 and 3 (as before). 
# We select the first and last speaker for each.

mfsc_one_1 = mfscs[ones[0]][:][:,:]
mfsc_one_2 = mfscs[ones[14]][:][:,:]
mfsc_eight_1 = mfscs[eights[0]][:][:,:]
mfsc_eight_2 = mfscs[eights[13]][:][:,:]

mfcc_two_1 = mfccs[ones[0]][:][:,:]
mfcc_two_2 = mfccs[ones[14]][:][:,:]
mfcc_eight_1 = mfccs[eights[13]][:][:,:]
mfcc_eight_2 = mfccs[eights[13]][:][:,:]

#correlation matrix.

mfsc_one_1 = pd.DataFrame(mfscs[ones[0]][:][:,:])
mfsc_one_2 = pd.DataFrame(mfscs[ones[14]][:][:,:])
mfsc_eight_1 = pd.DataFrame(mfscs[eights[0]][:][:,:])
mfsc_eight_2 = pd.DataFrame(mfscs[eights[13]][:][:,:])

mfcc_one_1 = pd.DataFrame(mfccs[ones[0]][:][:,:])
mfcc_one_2 = pd.DataFrame(mfccs[ones[14]][:][:,:])
mfcc_eight_1 = pd.DataFrame(mfccs[eights[0]][:][:,:])
mfcc_eight_2 = pd.DataFrame(mfccs[eights[13]][:][:,:])

counter = 0
titles = ['1 (1)','1 (14)', '8 (1)', '8 (13)']
fig, [[ax1, ax2], [ax3, ax4]] = plt.subplots(2, 2, figsize=(8, 8))
cmapm = sns.diverging_palette(220, 10, as_cmap=True, sep=100)

for ax, data in zip([ax1, ax2, ax3, ax4],[mfsc_one_1, mfsc_one_2, mfsc_eight_1, mfsc_eight_2]):
    
    pic = ax.matshow(data.corr(), cmap = cmapm)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    plt.colorbar(pic, cax=cax, orientation='vertical')
    ax.set_title("MFSCs Correlation Matrix with colorbar - " + titles[counter])
    counter += 1
    
fig.tight_layout()
plt.show()

counter = 0
fig, [[ax1, ax2], [ax3, ax4]] = plt.subplots(2, 2, figsize=(8, 8))


for ax, data in zip([ax1, ax2, ax3, ax4],[mfcc_one_1, mfcc_one_2, mfcc_eight_1, mfcc_eight_2]):
    
    pix = ax.matshow(data.corr(), cmap = cmapm)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    plt.colorbar(pix, cax=cax, orientation='vertical')
    ax.set_title("MFCCs Correlation Matrix with colorbar - " +titles[counter])
    counter += 1
    
fig.tight_layout()
plt.show()
dunno = [mfccs, delta, delta2]

# For each sample (utterance), I want to have a vector that contains the mean values of the MFCCs, delta, delta2, and another vector with the corresponding variance values.
# I do this for every utterance (they have the same number of rows anyway) and create 39-column vectors for each utterance.

all_values = list(map(np.hstack, zip(mfccs, delta, delta2)))

# I go to each utterance and calculate the mean value for each feature (1x39). I put them all into an array (133x39).

mean_all_values = np.vstack([np.mean(arr, axis = 0) for arr in all_values])

#Same for var.

var_all_values = np.vstack([np.var(arr, axis = 0) for arr in all_values])

# I put the means and vars together for each utterance, but they come out in 2 rows, which I don't want.

temp = list(map(np.vstack, zip(mean_all_values, var_all_values)))
final = np.vstack([np.reshape(arr, (1, 78)) for arr in temp])

my_colnames = []

for k in range(2):
 
 if k == 0:
     
  for j in range(3):
    
   for i in range(13):
    
    if j == 0:
    
     new_str1 = 'mfcc_' + 'm_' + str(i+1)
     
    elif j == 1:
        
     new_str1 = 'delta_' + 'm_' + str(i+1)
     
    else:
        
     new_str1 = 'ddelta_' + 'm_' + str(i+1)   
     
    my_colnames.append(new_str1)
    
 elif k == 1:
     
  for j in range(3):
    
   for i in range(13):
    
    if j == 0:
    
     new_str1 = 'mfcc_' + 'var_' + str(i+1)
     
    elif j == 1:
        
     new_str1 = 'delta_' + 'var_' + str(i+1)
     
    else:
        
     new_str1 = 'ddelta_' + 'var_' + str(i+1)   
     
    my_colnames.append(new_str1)
    

df = pd.DataFrame(final, columns=my_colnames)

# For index, I use the speaker and the digit

df.insert(loc=0, column='speaker', value = my_data[1])
df.insert(loc=0, column='digit', value = my_data[2])

#I want to see the number and not the text for every digit.

text_to_integer = {
  'one': 1,
  'two': 2,
  'three': 3,
  'four': 4, 
  'five': 5, 
  'six': 6, 
  'seven': 7, 
  'eight': 8, 
  'nine': 9, 
  'ten': 10
}

new_list = []

new_list = [text_to_integer[x] for x in df['digit']]
df.insert(loc = 0, column='digit_int', value=new_list)

#Scatterplot

fig, [ax1, ax2] = plt.subplots(ncols=2, figsize=(16, 8))

lib2.plot_scatter(df, 'mfcc_m_1', 'mfcc_m_2', 'digit', 'speaker', 'Scatterplot of the mean of MFCC No. 1 and No. 2', ax1, "Mean for MFCC No. 1", "Mean for MFCC No. 2", 'tab10')  
lib2.plot_scatter(df, 'mfcc_var_1', 'mfcc_var_2', 'digit', 'speaker', 'Scatterplot of the var of MFCC No. 1 and No. 2', ax2, "Var for MFCC No. 1", "Var for MFCC No. 2", 'tab10')    

fig.tight_layout()
plt.show()

# I isolate the data that interests me.

x = df.loc[:, my_colnames]

#PCA is effected by scale so we need to scale the features in our data before applying PCA. 
# We use StandardScaler to help you standardize the dataset's features onto unit scale (mean = 0 and variance = 1) which is a requirement for the optimal performance of many machine learning algorithms.

x = StandardScaler().fit_transform(x)

pca2 = PCA(n_components=2)
principalComponents2 = pca2.fit_transform(x)

principalDf2 = pd.DataFrame(data = principalComponents2, columns = ['PC1', 'PC2'])
principalDf2.insert(loc=0, column='digit', value=my_data[2])

fig = plt.figure()

lib2.plot_scatter2(principalDf2, 'PC1', 'PC2', 'digit', 'Scatterplot of PC1 and PC2', 'PC1', 'PC2','cividis_r')
fig.tight_layout()
plt.show()

pca3 = PCA(n_components=3)
principalComponents3 = pca3.fit_transform(x)

principalDf3 = pd.DataFrame(data = principalComponents3, columns = ['PC1', 'PC2', 'PC3'])
principalDf3.insert(loc=0, column='digit', value=my_data[2])

#3d scatterplot

x = principalDf3['PC1']
y = principalDf3['PC2']
z = principalDf3['PC3'] 

fig = plt.figure(figsize = (10, 7))
ax = plt.axes(projection ="3d")

scatter3 = ax.scatter(x, y, z, s = 30, c = new_list, cmap='cividis_r')
ax.legend(*scatter3.legend_elements(), loc="best", title="Digits")

ax.set_title('3D scatterplot')
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")

plt.show()

#With the help of cumsum of (pca.explained_variance_ratio_) we can determine the ability to estimate how many components 
#are needed to describe the initial data
#We quantify how much of the total, 64-dimensional variance is contained within the first 2 components. 

print(f"The original variance retained using 2-component PCA is {(100*pca2.explained_variance_ratio_.cumsum()[-1]):.2f}%.")
print(f"The original variance retained using 3-component PCA is {(100*pca3.explained_variance_ratio_.cumsum()[-1]):.2f}%.")

#

X = df.loc[:, my_colnames]
y = df.loc[:, 'digit_int']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train_norm = scaler.transform(X_train)
X_test_norm = scaler.transform(X_test)

'''
clfs = {
        'gnb': Pipeline(steps = [('scaler', scaler), ('clf', GaussianNB())]),
        'cgnb': Pipeline(steps = [('scaler', scaler), ('clf', lib.CustomNBClassifier())]),
        'svm_l': Pipeline(steps = [('scaler', scaler), ('clf', SVC(kernel='linear'))]),
        'knn': Pipeline(steps = [('scaler', scaler), ('clf', KNeighborsClassifier(n_jobs = -1))]),
        'logreg': Pipeline(steps = [('scaler', scaler), ('clf',LogisticRegression(n_jobs=-1))])
       }
'''

#5-fold CV and test score for CustomNB

'''

model = lib2.CustomNBClassifier()
model.fit(X_train_norm, y_train)
ypred = model.predict(X_test_norm)
score_1 = np.mean(lib2.evaluate_classifier(model, X_train_norm, y_train.values, folds=5))
score_2 = model.score(X_test_norm, y_test.values)

#GaussianNB

prior_proba = lib2.calculate_priors(X_train_norm, y_train)
gauss = GaussianNB(priors=prior_proba)
gauss.fit(X_train_norm, y_train.values)
ypred = model.predict(X_test_norm)
score_gauss = np.mean(lib2.evaluate_classifier(gauss, X_train_norm, y_train.values, folds=5))
score_gauss_2 = model.score(X_test_norm, y_test.values)

#kNN

scaler = StandardScaler()
neighbs = np.linspace(1,50).astype('int')
metric = ['minkowski', 'manhattan', 'chebyshev']

clf = KNeighborsClassifier(n_jobs=-1)
pipe = Pipeline(steps = [('scaler', scaler), ('clf', clf)])

estimator = GridSearchCV(pipe, dict(clf__n_neighbors = neighbs, clf__metric = metric), scoring = 'accuracy', n_jobs = -1, cv = 5)
score_knn = np.mean(lib2.evaluate_classifier(estimator, X_train, y_train.values, folds=5)) #cv score
kNN_acc = lib2.tuning_acc(estimator, X_train, y_train.values, X_test, y_test.values, "kNN") #test_score

#LogReg

clf = LogisticRegression()
pipe = Pipeline(steps = [('scaler', scaler), ('clf', clf)])

solvers = ['newton-cg', 'lbfgs', 'sag', 'saga']
Cs = np.linspace(0,2,10)

estimator = GridSearchCV(pipe, dict(clf__C = Cs, clf__solver = solvers), scoring = 'accuracy', n_jobs = -1, cv = 5)
score_logreg = np.mean(lib2.evaluate_classifier(estimator, X_train_norm, y_train.values, folds=5)) #cv_score
logreg_acc = lib2.tuning_acc(estimator, X_train_norm, y_train.values, X_test_norm, y_test.values, "logReg") #test_score

#SVC

clf = SVC(random_state=42)
pipe = Pipeline(steps = [('scaler', scaler), ('clf', clf)])

kernels=['linear', 'rbf', 'sigmoid']
Cs = np.linspace(1,1.9,10)
gammas = ['scale', 'auto']

estimator = GridSearchCV(pipe, dict(clf__C = Cs, clf__kernel = kernels, clf__gamma = gammas), scoring = 'accuracy', n_jobs = -1, cv = 5)
score_svc = np.mean(lib2.evaluate_classifier(estimator, X_train_norm, y_train.values, folds=5)) #cv_score
svc_acc = lib2.tuning_acc(estimator, X_train_norm, y_train.values, X_test_norm, y_test.values, "SVC") #test_score

#RNN, LSTM, GRU
#Φτιάχνω stack από δεκάδες αριθμών που είναι equidistant μεταξύ τους.
#Παίρνω τα ακόλουθα δεδομένα του προβλήματος:

X_train_whole, y_train_whole = lib2.data_generator(10000, N=10)

X_train_8, X_test_8, y_train_8, y_test_8 = train_test_split(X_train_whole, y_train_whole, test_size=0.3, random_state=42, shuffle=False) 
X_train_8, X_val, y_train_8, y_val = train_test_split(X_train_8, y_train_8, test_size=0.20, random_state=42, shuffle=False)

#τα μετατρέπω σε κατάλληλη μορφή για την 

train_features = torch.Tensor(X_train_8)
train_targets = torch.Tensor(y_train_8)
test_features = torch.Tensor(X_test_8)
test_targets = torch.Tensor(y_test_8)
val_features = torch.Tensor(X_val)
val_targets = torch.Tensor(y_val)
#Κάτι σαν το Blobdata που είχαμε φτιάξει στην προηγούμενη άσκηση.

train = TensorDataset(train_features, train_targets)
test = TensorDataset(test_features, test_targets)
val = TensorDataset(val_features, val_targets)

#Dataloader, κλάση του pytorch η οποία μας παρέχει έτοιμες συναρτήσεις προκειμένου να φορτώνουμε τα δεδομένα μας.
#Επειδή συνήθως δεν μπορούμε να φορτώσουμε όλο το σύνολο δεδομένων στη μνήμη, το χωρίζουμε στα λεγόμενα batches 
#τα οποία είναι τυχαίες δειγματοληψίες (χωρίς επανατοποθέτηση) του συνόλου δεδομένων.

BATCH_SZ = 32

train_d8 = DataLoader(train, batch_size = BATCH_SZ, drop_last=True)
test_d8 = DataLoader(test, batch_size = BATCH_SZ, drop_last=True)
val_loader = DataLoader(val, batch_size = BATCH_SZ, shuffle=False, drop_last=True)

# Useful for 1-1 validation
test_loader_one = DataLoader(test, batch_size=1, shuffle=False, drop_last=True)

learning_rate = 1e-2
device = "cpu"

n_epochs = 20
lr = 0.001

model_params = {'input_dim': X_train_8.shape[1], # Input is a 10x1 vector with sine values
                'hidden_dim' : 64,
                'layer_dim' : 3,
                'output_dim' : y_train_8.shape[1], # Output is a 10x1 vector with cosine values
               }

# Train RNN
print("Training the RNN model...")
model_rnn = lib2.Model_RNN(**model_params)

loss_function = nn.MSELoss(reduction="mean") # Because this is equivalent to a regression problem
optimizer = optim.Adam(model_rnn.parameters(), lr=lr)

opt = lib2.Optimizing(model=model_rnn, loss_function=loss_function, optimizer=optimizer)
opt.train(train_d8, val_loader, batch_size=BATCH_SZ, n_epochs=n_epochs, n_features=X_train_8.shape[1])

# Evaluate RNN
predictions_rnn, values_rnn = opt.evaluate(test_loader_one, batch_size=1, n_features=X_train_8.shape[1])
print("Evaluation of RNN completed.")

# Train LSTM
print("Training the LSTM model...")
model_lstm = lib2.Model_LSTM(**model_params)

loss_function = nn.MSELoss(reduction="mean") # Because this is equivalent to a regression problem
optimizer = optim.Adam(model_lstm.parameters(), lr=lr)

opt = lib2.Optimizing(model = model_lstm, loss_function=loss_function, optimizer=optimizer)
opt.train(train_d8, val_loader, batch_size=BATCH_SZ, n_epochs=n_epochs, n_features=X_train_8.shape[1])

# Evaluate LSTM
predictions_lstm, values_lstm = opt.evaluate(test_loader_one, batch_size=1, n_features=X_train_8.shape[1])
print("Evaluation of LSTM completed.")

# Train GRU
print("Training the GRU model...")
model_gru = lib2.Model_GRU(**model_params)

loss_function = nn.MSELoss(reduction="mean") # Because this is equivalent to a regression problem
optimizer = optim.Adam(model_gru.parameters(), lr=lr)

opt = lib2.Optimizing(model=model_gru, loss_function=loss_function, optimizer=optimizer)
opt.train(train_d8, val_loader, batch_size=BATCH_SZ, n_epochs=n_epochs, n_features=X_train_8.shape[1])

# Evaluate GRU
predictions_gru, values_gru = opt.evaluate(test_loader_one, batch_size=1, n_features=X_train_8.shape[1])
print("Evaluation of GRU completed.")

# Plotting the cosine values as estimated by each network
fig, [ax1, ax2, ax3] = plt.subplots(1,3, figsize=(18,5))

counter = 0

titles = ['RNN','LSTM','GRU']
xvals = np.arange(10)
random_point = randrange(len(predictions_rnn))

y_preds = (predictions_rnn[random_point], predictions_lstm[random_point], predictions_gru[random_point])
y_actuals = (values_rnn[random_point], values_lstm[random_point], values_gru[random_point])

for ax in [ax1, ax2, ax3]:
    im = ax.scatter(xvals, y_actuals[counter], color='red')
    im2 = ax.scatter(xvals, y_preds[counter], color='blue')
    ax.set_title('Actual points and prediction by '+ titles[counter])
    ax.set_xlabel('Point index')
    ax.set_ylabel('Cosine value')
    counter += 1

plt.show()

'''

#from here on we start the main lab's preparation.
#Step 9.
# We make use of the auxiliary code provided by the lab.

wavs_main, Fs_main, ids_main, y_main, speakers_main = lib2.parse_free_digits('./MainData/free-spoken-digit-dataset-master/recordings')

mfccs_main = lib2.extract_features(wavs_main, Fs = 8000) #mfccs_main
delta_main = [librosa.feature.delta(i) for i in mfccs_main] # deltas_main 
delta2_main = [librosa.feature.delta(i, order=2) for i in mfccs_main] # deltas-deltas_main
all_values_main = list(map(np.hstack, zip(mfccs_main, delta_main, delta2_main)))
#So we extracted 2400 train data and 600 test data.

X_train_main, X_test_main, y_train_main, y_test_main, spk_train_main, spk_test_main = lib2.parser_main(wavs_main, Fs_main, ids_main, y_main, speakers_main, all_values_main, delta_main, delta2_main)

# However, we also need the validation data for proper hyperparameter tuning.
# We use stratify = y_train_main so that each set contains approximately the same percentage of samples of each target class as the complete set.

X_train_main, X_val_main, y_train_main, y_val_main = train_test_split(X_train_main, y_train_main, test_size = 0.2, random_state = 42, stratify = y_train_main)

# The split is now training-validation-testing = 1920-480-600
# We should probably scale the data judging from the functions given to us from the lab.
#Also we should scale them because of the GMM that follows..

scale_fn = lib2.make_scale_fn(X_train_main)

X_train_main = scale_fn(X_train_main)
X_val_main = scale_fn(X_val_main)
X_test_main = scale_fn(X_test_main)

#Step 10.
# Initially, we need to construct a function that isolates each different digit so that we can build a model for each digit.

# As expected due to the stratified split, I get the same amount of data for each category.

digits_main = lib2.my_digit(X_train_main, y_train_main)

# Because we have many sequences of observations, hmmlearn tells us that we must concatenate them into a single array and count their lengths.
# So, that is what we do below.
 
all_main = list(map(np.vstack, digits_main))

# I put the means and vars into one row for each speaker.

length_main = list(map(len, all_main))

#The transition probability matrix need not to be ergodic. For instance, a left-right HMM can be defined as follows.
#Hidden Markov Model with Gaussian mixture emissions.
#diag — each state uses a diagonal covariance matrix (default).
#n_iter: Maximum number of iterations to perform.

val_scores = np.zeros((4,5))
best = 0

for n_HMM in range(1, 5):
    
    for n_GMM in range(1, 6):
        
        HMMs = lib2.gmmhmm_train(n_HMM, n_GMM, all_main, length_main)
        results = lib2.hmm_predict(HMMs, X_val_main, y_val_main)
        val_scores[n_HMM-1][n_GMM-1] = results[0]
        
        if results[0] > best:
            
            best = results[0]
            best_clf = HMMs
            best_n_HMM = n_HMM + 1
            best_n_GMM = n_GMM + 1

final_val = lib2.hmm_predict(best_clf, X_val_main, y_val_main)
final_test = lib2.hmm_predict(best_clf, X_test_main, y_test_main)
        
classes_main = np.arange(0,10,1)

cf_matrix_val = confusion_matrix(final_val[1], final_val[2])
cf_matrix_test = confusion_matrix(final_test[1], final_test[2])

lib2.plot_confusion_matrix(cf_matrix_val, classes_main, normalize = False, title = 'Validation set', cmap = plt.cm.Blues)
lib2.plot_confusion_matrix(cf_matrix_test, classes_main, normalize = False, title = 'Test set', cmap = plt.cm.Blues)

#Step 14.

# I extract my data once again to "tweak" them from scratch.
# We append _nn to each data item to show that it is intended for use only in the neural network construction step.

wavs_main_nn, Fs_main_nn, ids_main_nn, y_main_nn, speakers_main_nn = lib2.parse_free_digits('./MainData/free-spoken-digit-dataset-master/recordings')

mfccs_main_nn = lib2.extract_features(wavs_main, Fs = 8000) #mfccs_main
delta_main_nn = [librosa.feature.delta(i) for i in mfccs_main] # deltas_main 
delta2_main_nn = [librosa.feature.delta(i, order=2) for i in mfccs_main] # deltas-deltas_main
all_values_main_nn = list(map(np.hstack, zip(mfccs_main_nn, delta_main_nn, delta2_main_nn)))

X_train_main_nn, X_test_main_nn, y_train_main_nn, y_test_main_nn, spk_train_main_nn, spk_test_main_nn = lib2.parser_main(wavs_main_nn, Fs_main_nn, ids_main_nn, y_main_nn, speakers_main_nn, all_values_main_nn, delta_main_nn, delta2_main_nn)

X_train_main_nn, X_val_main_nn, y_train_main_nn, y_val_main_nn = train_test_split(X_train_main_nn, y_train_main_nn, test_size = 0.2, random_state = 42, stratify = y_train_main_nn)

#The split is now training-validation-testing = 1920-480-600
#We should probably scale the data judging from the functions given to us from the lab.

scale_fn = lib2.make_scale_fn(X_train_main_nn)

X_train_main_nn = scale_fn(X_train_main_nn)
X_val_main_nn = scale_fn(X_val_main_nn)
X_test_main_nn = scale_fn(X_test_main_nn)

#It's common in neural network training to pad all sequences to be as long as the longest one. 
#This is done to simplify the code. However, the theory fully supports having sequences of different lengths.
#Furthermore, the time it took for our neural to work with padded sequences was nothing compared to 
#the time it took for our neural to work without padded sequences

# For the LSTM, in order for operations to be performed in a so-called batched manner, we must provide the LSTM with tensors of size 
# [n_max_frames, n_MFCCs] 
# where n_max_frames is a hyperparameter that we define before training.

lengths_train = []
lengths_val = []
lengths_test = []

#We extract the number of rows for every sample we have.
for i in range(len(X_train_main_nn)):
    
    lengths_train.append(X_train_main_nn[i].shape[0])

for i in range(len(X_test_main_nn)):
    
    lengths_test.append(X_test_main_nn[i].shape[0])

for i in range(len(X_val_main_nn)):
    
    lengths_val.append(X_val_main_nn[i].shape[0])

# maximum number of frames per set. Might be needed for padding.
n_max_frames_train = np.max(lengths_train)
n_max_frames_test = np.max(lengths_test)
n_max_frames_val = np.max(lengths_val)

# I will construct my sets in such a way that I have the datum with the most frames first, and they will descend until they reach the datum with the fewest frames.
# Obviously, I want to keep the index they belonged to originally so I know which speaker it was, which digit, and which utterance.
# We achieve this below:
# I create a list with the indices of as many elements as I have in each dataset.   
train_indices = np.arange(0, len(lengths_train), 1) 
val_indices = np.arange(0, len(lengths_val), 1)
test_indices = np.arange(0, len(lengths_test), 1)

# I sort them while keeping the indices of each one.
# We sort it this way because of:
# 'For unsorted sequences, use enforce_sorted = False. 
# If enforce_sorted is True, the sequences should be sorted by length in a decreasing order'
# Where unsorted sequence is a boolean parameter of pack_padded_sequence.
sort_train_indices = [x for _,x in sorted(zip(lengths_train, train_indices), reverse=True)] 
lengths_train = sorted(lengths_train, reverse=True) 

sort_val_indices = [x for _,x in sorted(zip(lengths_val, val_indices), reverse=True)] 
lengths_val = sorted(lengths_val, reverse=True)

sort_test_indices = [x for _,x in sorted(zip(lengths_test, test_indices), reverse=True)]
lengths_test = sorted(lengths_test, reverse=True)

# We now rearrange the features vectors by descending n_features order
X_train_upd, y_train_upd = X_train_main_nn.copy(), y_train_main_nn.copy()
X_test_upd, y_test_upd = X_test_main_nn.copy(), y_test_main_nn.copy()
X_val_upd, y_val_upd = X_val_main_nn.copy(), y_val_main_nn.copy()

for i in range(len(X_train_main_nn)):
    X_train_upd[i] = X_train_main_nn[sort_train_indices[i]]
    y_train_upd[i] = y_train_main_nn[sort_train_indices[i]]
    
for i in range(len(X_val_main_nn)):
    X_val_upd[i] = X_val_main_nn[sort_val_indices[i]]
    y_val_upd[i] = y_val_main_nn[sort_val_indices[i]]
    
for i in range(len(X_test_main_nn)):
    X_test_upd[i] = X_test_main_nn[sort_test_indices[i]]
    y_test_upd[i] = y_test_main_nn[sort_test_indices[i]]

#names
X_train, y_train = X_train_upd, y_train_upd
X_val, y_val = X_val_upd, y_val_upd
X_test, y_test = X_test_upd, y_test_upd

# We will need the lengths in the following format for pack_padded_sequence.
lengths_train = torch.as_tensor(lengths_train, dtype=torch.int64)
lengths_val = torch.as_tensor(lengths_val, dtype=torch.int64)
lengths_test = torch.as_tensor(lengths_test, dtype=torch.int64)

#Turn them into Tesnsors
X_train = [torch.from_numpy(item).float() for item in X_train]
X_val = [torch.from_numpy(item).float() for item in X_val]
X_test = [torch.from_numpy(item).float() for item in X_test]

#I use Padding with PyTorch
X_train1 = pad_sequence(X_train, batch_first=True)
X_val1 = pad_sequence(X_val, batch_first=True)
X_test1 = pad_sequence(X_test, batch_first=True)

#Turn them into Tesnsors
train_targets = torch.Tensor(y_train).type(torch.LongTensor)
test_targets = torch.Tensor(y_test).type(torch.LongTensor)
val_targets = torch.Tensor(y_val).type(torch.LongTensor)

# Creating the dataset
train = TensorDataset(X_train1, train_targets)
test = TensorDataset(X_test1, test_targets)
val = TensorDataset(X_val1, val_targets)

batch_size = 1

train_loader = DataLoader(train, batch_size=batch_size, shuffle=False, drop_last=False)
test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, drop_last=False)
val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, drop_last=False)

test_loader_one = DataLoader(test, batch_size=1, shuffle=False, drop_last=False)

print("Data preparation complete.")

val_lengths = []
i = 0

while (i < len(lengths_val)):
    
    helperlist = []
    
    for j in range(batch_size):
        
        helperlist.append(lengths_val[i])
        i += 1
        
    val_lengths.append(helperlist)

train_lengths = []
i = 0

while (i < len(lengths_train)):
    
    helperlist = []
    
    for j in range(batch_size):
    
        helperlist.append(lengths_train[i])
        i += 1
    
    train_lengths.append(helperlist)

test_lengths = []
i = 0

while (i < len(lengths_test)):
    
    helperlist = []
    
    for j in range(batch_size):
    
        helperlist.append(lengths_test[i])
        i += 1
    
    test_lengths.append(helperlist)

test_lengths_one = []

for i in range(len(lengths_test)):

    test_lengths_one.append([lengths_test[i]])

print("Training time.")

input_dim = 39 
output_dim = 10 
hidden_dim = 40 #hidden features
layer_dim = 1 
batch_size = 1 #we choose 1-1 training and evaluation
dropout = 0.0 #dropout probability
n_epochs = 100 #self-explanatory
learning_rate = 0.005 #self-explanatory
weight_decay = 1e-6 #l2 regularization
patience = 10
bidirectional = False

#Train and run the model
model = lib2.final_LSTM(input_dim, hidden_dim, layer_dim, output_dim)

loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = learning_rate, weight_decay = weight_decay)

opt = lib2.final_Optimization(model = model, loss_function = loss_function, optimizer = optimizer)
opt.train(train_loader, train_lengths, val_loader, val_lengths, batch_size = batch_size, n_epochs = n_epochs, n_features = input_dim)

print("loss graph.")

opt.plot_losses()

predictions, values = opt.evaluate(test_loader_one, test_lengths_one, batch_size=1, n_features=input_dim)

differs = []

for i in range(len(predictions)):
    
    differs.append(predictions[i][0] - values[i][0])

counter = 0

for i in range(len(differs)):
    
    if differs[i] == 0:
        
        counter += 1

print(f"LSTM's accuracy on the test data = {(counter/len(differs)*100):.2f}%.")
   
cf_matrix = confusion_matrix(values, predictions)
classes = np.arange(0,10,1)

lib2.plot_confusion_matrix(cf_matrix, classes, cmap='Blues')






