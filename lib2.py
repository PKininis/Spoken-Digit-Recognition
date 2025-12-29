import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from glob import glob
import itertools
from random import randrange

import librosa

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm
import librosa.display
import seaborn as sn
from mpl_toolkits.axes_grid1 import make_axes_locatable
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from mpl_toolkits.axes_grid1 import make_axes_locatable

from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

import torch
from torch.utils.data import Dataset
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pad_packed_sequence, pack_padded_sequence
from torch.nn import functional as F

from collections import defaultdict

from hmmlearn.hmm import GMMHMM

from sklearn.utils._testing import ignore_warnings
from sklearn.exceptions import ConvergenceWarning

device = "cpu"

import warnings
warnings.simplefilter(action="ignore", category=DeprecationWarning)
warnings.simplefilter(action = "ignore" , category=DeprecationWarning)
ignore_warnings(category=ConvergenceWarning)
warnings.filterwarnings('ignore')
@ignore_warnings(category=ConvergenceWarning)
@ignore_warnings(category=UserWarning)

def mysplit(s):
  # Splits a string which ends to a numerical value
  # into two substring, the former consisting of its characters, 
  # and the latter consisting of its numerical suffix. 

  head = s.rstrip('0123456789')
  tail = s[len(head): ]
  return head, tail

def mysplit_list(l):
  # Same as mypsplit, but for a list of such strings.

  li_head = []
  li_tail = []
  
  for x in l:
      
    li_head.append(mysplit(x)[0])
    li_tail.append(mysplit(x)[1])
  
  return li_head, li_tail

def data_parser(directory):
    # Parse relevant dataset info
        
    files = glob(os.path.join(directory, '*.wav'))
        
    fnames = [f.split('\\')[1].split('.')[0].split('_') for f in files]
    my_names = [f[0] for f in fnames]
    fnames_split = mysplit_list(my_names)
        
    y = fnames_split[0]
    speakers = fnames_split[1]
    
    _, Fs = librosa.core.load(files[0], sr=None)

    def read_wav(f):
        
      wav, _ = librosa.core.load(f, sr=None)
      
      return wav

    wavs = [read_wav(f) for f in files]
    
    print("Total wavs: {}. Fs = {} Hz".format(len(wavs), Fs))

    # Returns the wav arrays, the speaker (from 1 to 13) and the corresponding 
    # digit written in string format
    return wavs, speakers, y

@ignore_warnings(category=UserWarning)
@ignore_warnings(category=ConvergenceWarning)
def extract_features(wavs, n_mfcc = 13, Fs=16000, mfcc=True):
    
    # Extract MFCCs for all wavs
    window = 25 * Fs // 1000
    step = 10 * Fs // 1000
    if mfcc:
        
      frames = [
          librosa.feature.mfcc(wav, Fs, n_fft = window, hop_length = step, n_mfcc = n_mfcc).T
          
          for wav in tqdm(wavs, desc="Extracting mfcc features...")
      ]

      print("Feature extraction completed with {} mfccs per frame".format(n_mfcc))
    
    else:
    # Exctract frames. 
     frames = [
        librosa.feature.melspectrogram(y = wav, sr = Fs, n_fft = window, hop_length = step, n_mels = n_mfcc).T
        
        # Progress statistics. 
        for wav in tqdm(wavs, desc="Extracting mfsc features...")
     ]
     
     print("Feature extraction completed with {} mfscs per frame".format(n_mfcc))
    
    return frames

def mean(k):
  
  new_mean = []
  
  for l in range(133):
      
   for i in range(13):
       
    new_mean.append(np.mean(k[l][:, i]))
    
  return new_mean

def var(k):
  
  new_var = []
  
  for l in range(133):
      
   for i in range(13):
       
    new_var.append(np.var(k[l][:, i]))
    
  return new_var

def plot_scatter(data, x, y, hue, style, title, ax, xlabel, ylabel, palette, **kwargs):
    
    sns.scatterplot(data, x = x, y = y, hue = hue, style = style, palette = palette , ax = ax, **kwargs)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

def plot_scatter2(data, x, y, hue, title, xlabel, ylabel, palette, **kwargs):
    
    sns.scatterplot(data, x = x, y = y, hue = hue, palette = palette , **kwargs)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

def digit_mean(X, y, digit):
    '''Calculates the mean for all instances of a specific digit

    Args:
        X (np.ndarray): Digits data (nsamples x nfeatures)
        y (np.ndarray): Labels for dataset (nsamples)
        digit (int): The digit we need to select

    Returns:
        (np.ndarray): The mean value of the digits for every pixel
    '''
    
    a = np.array(X[digit == y])
    mean_of_every_pixel = a.mean(axis = 0)
    return mean_of_every_pixel       
            
def digit_variance(X, y, digit):
    '''Calculates the variance for all instances of a specific digit

    Args:
        X (np.ndarray): Digits data (nsamples x nfeatures)
        y (np.ndarray): Labels for dataset (nsamples)
        digit (int): The digit we need to select

    Returns:
        (np.ndarray): The variance value of the digits for every pixel
    '''
    a = np.array(X[digit == y])
    var_of_every_pixel = a.var(axis = 0)
    return var_of_every_pixel

@ignore_warnings(category=UserWarning)  
@ignore_warnings(category=ConvergenceWarning)
def calculate_priors(X, y):
    """Return the a-priori probabilities for every class

    Args:
        X (np.ndarray): Digits data (nsamples x nfeatures)
        y (np.ndarray): Labels for dataset (nsamples)

    Returns:
        (np.ndarray): (n_classes) Prior probabilities for every class
    """
    '''
    prob = []    
        
    for i in range(10):
        
        counter = 0
        
        for j in range(y.shape[0]):
        
           if y[j] == i:
            
             counter += 1
            
        prob.append(counter/y.shape[0])
        
    #unique, counts = np.unique(y, return_counts = True)        
    
    return (np.array((prob)))
    '''
    prob = []
    for i in range(1,10):
        prob.append((y == i).sum()/y.shape[0])
    return np.array(prob)

@ignore_warnings(category=UserWarning)
@ignore_warnings(category=ConvergenceWarning)
class CustomNBClassifier(BaseEstimator, ClassifierMixin):
    """Custom implementation Naive Bayes classifier"""

    def __init__(self, use_unit_variance=False, thermal=1e-9):
        
        self.use_unit_variance = use_unit_variance
        self.digits = np.arange(10)
        self.apriori = None
        self.char_means = None
        self.char_var = None
        self.thermal = thermal
        self.digits = np.arange(1,10)

    def fit(self, X, y):
        """
        This should fit classifier. All the "work" should be done here.

        Calculates self.X_mean_ based on the mean
        feature values in X for each class.

        self.X_mean_ becomes a numpy.ndarray of shape
        (n_classes, n_features)

        fit always returns self.
        """
        apriori = calculate_priors(X, y)
        self.apriori = apriori
        
        mean_for_every_digit = np.empty([10, X.shape[1]])
        vars_for_every_digit = np.empty([10, X.shape[1]])
        
        for i in range(1,10):
            
            mean_for_every_digit[i-1] = digit_mean(X, y, i)
            
            if self.use_unit_variance == False:
                
              vars_for_every_digit[i-1] = digit_variance(X, y, i)
             
            else:
                
                vars_for_every_digit[i-1].fill(1.0)
                
        if self.use_unit_variance == False:
            
            temp = self.thermal*vars_for_every_digit.max()
            
        #it seems we have run into some kind of trouble with the NaN values of var
        if self.use_unit_variance == False:
            
          vars_for_every_digit += temp

        self.char_means = mean_for_every_digit
        self.char_var = vars_for_every_digit
             
        return self
        
    def log_gaussian(self, digit, j):
        
        mean = self.char_means[digit-1]
        var = self.char_var[digit-1]
        
        return -np.log(np.sqrt(2 * np.pi * var)) - (np.power(j - mean, 2) / (2 * var))
        
    def predict(self, X):
        """
        Make predictions for X based on the
        euclidean distance from self.X_mean_
        """
        prediction = []

        for j in X:
            
            temp = []
            
            for i in range(1, 10):
                
                posterior = 0.0
                
                apriori = self.apriori[i-1]
                
                gauss_value = self.log_gaussian(i, j)
                    
                for k in gauss_value:
                
                 posterior += k
                
                posterior += np.log(apriori)
   
                temp.append(posterior) 

            prediction.append(self.digits[np.argmax(temp)])
        
        self.prediction = np.array(prediction)
                
        return self.prediction

    def score(self, X, y):
        """
        Return accuracy score on the predictions
        for X based on ground truth y
        """
        '''
        prediction = self.predict(X)
        
        diff = prediction - y
        
        counter = 0
        
        for i in range(y.shape[0]):  
          
          if diff[i] == 0:
            
            counter += 1
            
        return (counter/y.shape[0])*100
       '''
        yhat = self.predict(X)
        differ = y-yhat
        return (differ == 0).sum()/y.shape[0]

@ignore_warnings(category=UserWarning)    
@ignore_warnings(category=ConvergenceWarning)    
def tuning_acc(estimator, X, y, X_test, y_test, name):
    
    print(f"Initializing grid search for {name} ")
    
    estimator.fit(X, y)
    
    print(estimator.best_params_)
    
    preds = estimator.predict(X_test)
    
    print(f"The accuracy on the test set is {100*accuracy_score(y_test, preds):.2f}%.")

    return estimator

@ignore_warnings(category=UserWarning)
@ignore_warnings(category=ConvergenceWarning)
def evaluate_classifier(clf, X, y, folds=5):
    """Returns the 5-fold accuracy for classifier clf on X and y

    Args:
        clf (sklearn.base.BaseEstimator): classifier
        X (np.ndarray): Digits data (nsamples x nfeatures)
        y (np.ndarray): Labels for dataset (nsamples)

    Returns:
        (float): The 5-fold classification score (accuracy)
    """
    
    scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
    
    return scores

class Model_RNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        super(Model_RNN, self).__init__()

        # How many hidden features to keep
        self.hidden_dim = hidden_dim
        
        # How many stacked RNNs
        self.layer_dim = layer_dim

        # RNN layers
        self.rnn = nn.RNN(input_dim, hidden_dim, layer_dim, batch_first=True)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # Initial hidden state (zeroes)
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).requires_grad_()

        # Forward propagation
        output, h0 = self.rnn(x, h0.detach())

        # reshape to fit the final layer
        output = output[:, -1, :]

        # Convert to shape (batch_size, output_dim)
        output = self.fc(output)
        
        return output

class Model_LSTM(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        
        #Πάντα εκτελείται η παρακάτω εντολή για κάποιον λόγο.
        super(Model_LSTM, self).__init__()

        # The number of features in the hidden state h
        self.hidden_dim = hidden_dim
        
        # Number of recurrent layers (How many stacked LSTMs)
        self.layer_dim = layer_dim

        # LSTM layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first = True)
        
        # The linear layer that maps from hidden state space to tag space
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        
        # Initial hidden state (zeroes)
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).requires_grad_()
        
        # Initial cell state (zeroes)
        c0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).requires_grad_()

        # Forward propagation, now also includes cell state
        output, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))

        # reshape to fit the final layer
        output = output[:, -1, :]

        # Convert to shape (batch_size, output_dim)
        output = self.fc(output)

        return output

class Model_GRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim):
        super(Model_GRU, self).__init__()

        # How many hidden features to keep
        self.hidden_dim = hidden_dim
        # How many stacked LSTMs
        self.layer_dim = layer_dim

        # GRU layers
        self.gru = nn.GRU(input_dim, hidden_dim, layer_dim, batch_first=True)
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # Initial hidden state (zeroes)
        h0 = torch.zeros(self.layer_dim, x.size(0), self.hidden_dim).requires_grad_()

        # Forward propagation
        output, _ = self.gru(x, h0.detach())

        # reshape to fit the final layer
        output = output[:, -1, :]

        # Convert to shape (batch_size, output_dim)
        output = self.fc(output)

        return output
    
def my_sin(t):
       
  return np.sin(2 * np.pi * 40 * t)

def my_cos(t):
    
  return np.cos(2 * np.pi * 40 * t)

def random_points(N = 10):
    
    points = np.zeros(N)
    initial_point = np.random.uniform(0, 1, 1)[0] 
    
    for k in range(N):
        
        points[k] = initial_point + k / (2*(np.pi)*40)
        
    return points 

def data_generator(n_samples, N=10):
  
  # Generates n_samples-sequences of length N=10.
  first = random_points(N)
  
  for i in range(n_samples - 1): 
      
    whole = np.vstack((first, random_points(N)))
    first = whole
    
  X_train_whole = my_sin(whole)
  y_train_whole = my_cos(whole)
  
  return X_train_whole, y_train_whole
    
class Optimizing:
    def __init__(self, model, loss_function, optimizer):
        self.model = model
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.train_losses = []
        self.val_losses = []
        
    def tstep(self, x, y):
        
        self.model.train() # Sets model to train mode

        yhat = self.model(x) # predictions on x

        loss = self.loss_function(y, yhat) # loss depending on ground truth

        loss.backward() # backpropagation

        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss.item() # Returns the loss

    def train(self, train_loader, val_loader, batch_size=64, n_epochs=50, n_features=1):

        for epoch in range(1, n_epochs + 1):
            batch_losses = []
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.view([batch_size, -1, n_features]).to(device)
                y_batch = y_batch.to(device)
                loss = self.tstep(x_batch, y_batch)
                batch_losses.append(loss)
            training_loss = np.mean(batch_losses) # mean value of total losses is this epoch's loss
            self.train_losses.append(training_loss) # keep it to plot in the end

            with torch.no_grad():
                batch_val_losses = []
                for x_val, y_val in val_loader:
                    x_val = x_val.view([batch_size, -1, n_features]).to(device)
                    y_val = y_val.to(device)
                    self.model.eval()
                    yhat = self.model(x_val)
                    val_loss = self.loss_function(y_val, yhat).item()
                    batch_val_losses.append(val_loss)
                validation_loss = np.mean(batch_val_losses)
                self.val_losses.append(validation_loss) # keep it to plot in the end

            if epoch == n_epochs:
                print(f"Training Complete. Final training loss: {training_loss:.14f}\t Final validation loss: {validation_loss:.14f}")

    def evaluate(self, test_loader, batch_size=1, n_features=1):
        with torch.no_grad():
            predictions = [] # predicted values
            values = [] # ground truth
            for x_test, y_test in test_loader:
                x_test = x_test.view([batch_size, -1, n_features]).to(device)
                y_test = y_test.to(device)
                self.model.eval()
                yhat = self.model(x_test)
                predictions.append(yhat.to(device).detach().numpy())
                values.append(y_test.to(device).detach().numpy())

        return predictions, values

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    
    if normalize:
        
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
        
    else:
        
        print('Confusion matrix, without normalization')
        
    print(cm)

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        
        plt.text(j, i, format(cm[i, j], fmt), horizontalalignment="center", color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

def parse_free_digits(directory):
    # Parse relevant dataset info
    files = glob(os.path.join(directory, "*.wav"))
    fnames = [f.split("\\")[1].split(".")[0].split("_") for f in files]
    ids = [f[2] for f in fnames]
    y = [int(f[0]) for f in fnames]
    speakers = [f[1] for f in fnames]
    _, Fs = librosa.core.load(files[0], sr=None)

    def read_wav(f):
        
        wav, _ = librosa.core.load(f, sr=None)

        return wav

    # Read all wavs
    wavs = [read_wav(f) for f in files]

    # Print dataset info
    print("Total wavs: {}. Fs = {} Hz".format(len(wavs), Fs))

    return wavs, Fs, ids, y, speakers

def make_scale_fn(X_train):
    # Standardize on train data
    scaler = StandardScaler()
    scaler.fit(np.concatenate(X_train))
    
    print("Normalization will be performed using mean: {}".format(scaler.mean_))
    print("Normalization will be performed using std: {}".format(scaler.scale_))
    
    def scale(X):
        
        scaled = []

        for frames in X:
            
            scaled.append(scaler.transform(frames))
            
        return scaled
    
    return scale

def split_free_digits(frames, ids, speakers, labels):
    
    print("Splitting in train test split using the default dataset split")
    
    # Split to train-test
    
    X_train, y_train, spk_train = [], [], []
    X_test, y_test, spk_test = [], [], []

    ind_cnt = 0
    test_indices = []
    visited_ind = set()
    
    while (ind_cnt < 10): 
        
        new_ind = randrange(50)
        
        if (new_ind not in visited_ind):
            
            visited_ind.add(new_ind)
            ind_cnt += 1
            test_indices.append(str(new_ind))     
    print(test_indices)        
    for idx, frame, label, spk in zip(ids, frames, labels, speakers):
        
        if str(idx) in test_indices:
            
            X_test.append(frame)
            y_test.append(label)
            spk_test.append(spk)
            
        else:
            
            X_train.append(frame)
            y_train.append(label)
            spk_train.append(spk)

    return X_train, X_test, y_train, y_test, spk_train, spk_test

def parser_main(wavs_main, Fs_main, ids_main, y_main, speakers_main, mfccs_main, delta_main, delta2_main, n_mfcc=13):
    
    X_train, X_test, y_train, y_test, spk_train, spk_test = split_free_digits(mfccs_main, ids_main, speakers_main, y_main)

    return X_train, X_test, y_train, y_test, spk_train, spk_test

def my_digit(X, y):
    
    my_digit_0 = []
    
    for i in range(10):
        
        X_temp = []
        
        for j in range(len(y)):
            
            if y[j] == i:
                
                X_temp.append(X[j])
                
        my_digit_0.append(X_temp)
    
    return my_digit_0

def gmmhmm_train(n_HMM, n_GMM, all_main, length_main):
    
    params_dict = {'n_components': n_HMM,
           'n_mix': n_GMM,
          'covariance_type':'diag',
          'n_iter': 20,
          'init_params': "ts",
          'params': "cm"}
    
    if n_HMM == 1:
        
        startprob = np.array([1.0])
        transmat = np.array([[1.0]])
    
    elif n_HMM == 2:
        
        startprob = np.array([1.0, 0.0])
        transmat = np.array([[0.5, 0.5],[0.0, 1.0]])
        
    elif n_HMM == 3:
        
        startprob = np.array([1.0, 0.0, 0.0])
        transmat = np.array([[0.5, 0.5, 0.0],[0.0, 0.5, 0.5],[0.0, 0.0, 1.0]])
        
    else:
        
        startprob = np.array([1.0, 0.0, 0.0, 0.0])
        transmat = np.array([[0.5, 0.5, 0.0, 0.0],[0.0, 0.5, 0.5, 0.0],[0.0, 0.0, 0.5, 0.5],[0.0, 0.0, 0.0, 1.0]])
    
    HMMs = [] # Collection of HMMs - this whole ensemble is basically the classifier

    for i in range(10):
        
      # Model setup
      
      model = GMMHMM(**params_dict)
      model.startprob_ = startprob
      model.transmat_ = transmat
      
      # Model training
      
      model.fit(all_main[i], length_main[i])
      HMMs.append(model)
    
    return HMMs
    
def hmm_predict(HMMs, X_val_main, y_val_main):
    
    pred = []
    
    for x in X_val_main:
        
        scores = []
        
        for i in range(10):
            
            #Computes the log probability under the particular model.
            #Βρίσκω 10 log probabilities.
            
            clf = HMMs[i]
            scores = np.append(scores, clf.score(x))

        pred.append(np.argmax(scores))
        
    pred = np.array(pred) 
    actual_values = np.array(y_val_main)
    
    counter = 0
    
    for j in range(len(y_val_main)):
        
        if pred[j] == actual_values[j]:
            
            counter += 1
    
    accuracy = 100*counter/len(y_val_main)
    
    return (accuracy, actual_values, pred)
                
# forked from https://github.com/Bjarten/early-stopping-pytorch/blob/master/pytorchtools.py
class EarlyStopping:
    
    """Early stops the training if validation loss doesn't improve after a given patience."""
    
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pth', trace_func=print):
        
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pth'
            trace_func (function): trace print function.
                            Default: print            
        """
        
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
    
    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        
        elif score < self.best_score + self.delta:
        
            self.counter += 1
            self.trace_func(f'Validation loss increase spotted. Early stopping counter: {self.counter} out of {self.patience}')
            
            if self.counter >= self.patience:
            
                self.early_stop = True
        else:
           
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        
        '''Saves model when validation loss decrease.'''
        
        if self.verbose:
            
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        
        torch.save(model.state_dict(), self.path)
        
        self.val_loss_min = val_loss

#final LSTM model, step 14

class final_LSTM(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, layer_dim, output_dim,  bidirectional=False):
        
        super(final_LSTM, self).__init__()
        
        self.D = 2 if bidirectional else 1

        # The number of features in the hidden state h
        self.hidden_dim = hidden_dim
        
        # Number of recurrent layers (How many stacked LSTMs)
        self.layer_dim = layer_dim

        # LSTM layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, layer_dim, batch_first = True, bidirectional = bidirectional)
        
        # The linear layer that maps from hidden state space to tag space
        dhidden = int(self.D*hidden_dim)
        self.fc = nn.Linear(dhidden, output_dim)

    def forward(self, x):
        
        dlayers = int(self.D*self.layer_dim)
        
        unpacked_x, unpacked_lengths = pad_packed_sequence(x, batch_first=True)
        b_size = len(unpacked_lengths)
        
        # Initial hidden state (zeroes)
        h0 = torch.zeros(dlayers, b_size, self.hidden_dim).requires_grad_()
        
        # Initial cell state (zeroes)
        c0 = torch.zeros(dlayers, b_size, self.hidden_dim).requires_grad_()

        # Forward propagation, now also includes cell state
        output, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        
        unpacked, unpacked_len = pad_packed_sequence(output, batch_first=True)
        output = unpacked

        # reshape to fit the final layer
        output = output[:, -1, :]

        # Convert to shape (batch_size, output_dim)
        output = self.fc(output)

        return output


class final_Optimization:
    
    def __init__(self, model, loss_function, optimizer):
        
        self.model = model
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.train_losses = []
        self.val_losses = []
        
    def tstep(self, x, y):
        
        self.model.train() # Sets model to train mode

        yhat = self.model(x) # predictions on x

        loss = self.loss_function(yhat, y) # loss depending on ground truth

        loss.backward() # backpropagation

        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss.item() # Returns the loss

    def train(self, train_loader, train_lengths, val_loader, val_lengths, batch_size = 64, n_epochs = 50, n_features = 1, patience = -1):
        
        if patience != -1:
            
           early_stopping = EarlyStopping(patience=patience, verbose=False)

        for epoch in range(1, n_epochs + 1):
            
            batch_losses = []
            batch_counter = 0
            
            for x_batch, y_batch in train_loader:
                
                x_batch = x_batch.view([batch_size, -1, n_features]).to(device)
                y_batch = y_batch.to(device)
                x_batch = pack_padded_sequence(x_batch, train_lengths[batch_counter], batch_first=True)
                loss = self.tstep(x_batch, y_batch)
                batch_losses.append(loss)
                batch_counter += 1
            
            training_loss = np.mean(batch_losses) # mean value of total losses is this epoch's loss
            self.train_losses.append(training_loss)

            with torch.no_grad():
                
                batch_val_losses = []
                batch_counter = 0
                
                for x_val, y_val in val_loader:
                    
                    x_val = x_val.view([batch_size, -1, n_features]).to(device)
                    y_val = y_val.to(device)
                    x_val = pack_padded_sequence(x_val, val_lengths[batch_counter], batch_first=True)
                    self.model.eval()
                    yhat = self.model(x_val)
                    val_loss = self.loss_function(yhat, y_val).item()
                    batch_val_losses.append(val_loss)
                    batch_counter += 1
                
                validation_loss = np.mean(batch_val_losses)
                self.val_losses.append(validation_loss) # keep it to plot in the end
            if patience != -1:
            # early stopping checks if the validation loss has increased, compared to the previous epoch
             early_stopping(validation_loss, self.model)
            
             if early_stopping.early_stop:
               print("Patience limit reached. Early stopping and going back to last checkpoint.")
               break

            print(f"[Epoch {epoch} out of {n_epochs} epochs] Training loss: {training_loss:.4f}\t Validation loss: {validation_loss:.4f}")
             
    def evaluate(self, test_loader, test_lengths, batch_size = 1, n_features = 1):
        
        with torch.no_grad():
            
            predictions = [] # predicted values
            values = [] # ground truth
            batch_counter = 0
            
            for x_test, y_test in test_loader:
            
                x_test = x_test.view([batch_size, -1, n_features]).to(device)
                y_test = y_test.to(device)
                x_test = pack_padded_sequence(x_test, test_lengths[batch_counter], batch_first=True)
                self.model.eval()
                yhat = self.model(x_test)
                batch_counter += 1
                
                yhat = F.log_softmax(yhat, dim=1).argmax(dim=1)
                predictions.append(yhat.to(device).detach().numpy())
                values.append(y_test.to(device).detach().numpy())

        return predictions, values
    
    def plot_losses(self):
    # To plot the final losses
    
      plt.plot(self.train_losses, label="Training loss", color = 'r')
      plt.plot(self.val_losses, label="Validation loss", color = 'c')
      plt.legend(loc='best')
      plt.ylabel('Mean Loss')
      plt.xlabel('Epochs')
      plt.title("Loss graph during the process of training the LSTM.")
      plt.show()
