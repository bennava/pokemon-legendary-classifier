# Ben Nava
# TAC 216
# Final Project
# This program compares the average Base Stat Total (BST) of two Pokémon Generations, chosen by the user. It also predicts whether a Pokémon is a legendary Pokémon based on its battle stats
# BST is the sum of HP, Attack, Defense, Special Attack, Special Defense, and Speed ~ Offers a quick way to see a Pokémon's overall stat potential.

# numpy, pandas, scikit-learn, and matplotlib.
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 

# main function: loads data, plots chosen generations, and predicts legendary status
def main():

    # load in dataset and modify
    poke = pd.read_csv('Pokemon.csv')
    poke = poke.set_index('#') # set index as # column and drop it
    poke.index.name = 'Pokédex Number' #rename index as 'Pokedex Number' to correspond pokemon to their pokedex number
    #print(poke.head(10))
    #poke.info()

    # data wrangle the dataset
        #leave NaN in rows as is since some NaNs will exist for certain rows

    poke = poke.drop_duplicates() #remove duplicate rows

    #scientific computation
    gen = poke.groupby('Generation')#create a groupby object that subsets pokemon to their respective generation
    totals = gen['Total'].mean() #base stat total (BST) trends over pokemon generation 
    #print(totals)

    #get input from user on generation they want to see
    valid = ['1','2','3','4','5','6'] #list of valid generation numbers to pick from
    
    pick = input('Compare two Pokémon Generations\' average Base Stat Total (BST).'+'\n\n'+ 'Pick your first generation (1-6): ')
    pick = pick.strip() #sanitize user input before while loop
    while pick not in valid: #if user doesn't pick from list, prompt again until they do
        pick = input('\n'+ 'Oops! Please pick a valid number for the first generation (1-6): ')
        pick = pick.strip() #sanitize user input
    gen1 = int(pick)  #convert user input to int

    pick = input('\n'+ 'Pick your second generation (1-6): ')
    pick = pick.strip() #sanitize before while loop
    while pick not in valid or pick == str(gen1): #prompt user if pick is not in list or matches the previous pick
        print('\n'+ 'Oops! You\'ve picked a generation out of range... or the same one...')
        pick = input('\n'+'Please pick a valid number for the second generation (1-6): ')
        pick = pick.strip() #sanitize user input
    gen2 = int(pick)#convert user input to int

    chosen_gens = totals.loc[[gen1, gen2]] #based off user input, get the correct BST and store in variable

    #plot 1: viz the data w/o ML processing and using user input

    fig,ax = plt.subplots(1,1, figsize = (13,8))

    ax.bar(chosen_gens.index.astype(str), chosen_gens.values, color = ['orange', 'skyblue'], label = [('Gen ' + str(gen1)), ('Gen '+ str(gen2))]) #turn index to str so number line doesn't form
    ax.set(xlabel = 'Generation', ylabel = 'Average Base Stat Total', ylim=(400,465), yticks=range(400,461,10), title = 'Existing Data: Average BST, Gen ' + str(gen1) +' vs Gen '+ str(gen2))
    ax.legend()
    fig.tight_layout() 
    fig.savefig('Bar Chart - Average BST')

    print('\nBar Chart generated! Please see \'Bar Chart - Average BST\' to view the comparison.')
    print('\nNow onto predicting a Pokémon\'s legendary status...')
    #machine learning - predict whether a pokemon is legendary based on only it's battle stats

    X = poke.drop(columns = ['Name', 'Type 1', 'Type 2', 'Total', 'Generation', 'Legendary']) #dropping name, types, total, generation, and legendary columns 
    y = poke['Legendary'] #y is only one column and the column to predict: 'Legendary'

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.15, random_state = 216, stratify=y) #split the data --> train/test split

    scaler = StandardScaler() #standarize columns to reduce weight of one battle stat over the other
    scaler.fit(X_train) #standarizing only X_train since this subset of data will be the one to influence model

    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns = X_train.columns, index = X_train.index) #create new data frame from X_train and and scale it 

    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns = X_test.columns, index = X_test.index) #scale testing data too since input will be going in model and need to match scaling of X_train

    mod = MLPClassifier(hidden_layer_sizes = (32), max_iter = 750) #init a MLP model. keep hidden layer size small 

    mod.fit(X_train_scaled, y_train) #start model learning process using our X training data that is scaled. use y train so that model knows answers for training data

    y_hat_test = mod.predict(X_test_scaled) #save output predictions model makes when given the X_test_scaled data

    acc = mod.score(X_test_scaled, y_test) * 100 #accuracy as a percentage
    print('\n' + 'For predicting a Pokémon\'s legendary status, our model\'s accuracy is '+ str(round(acc,1))+'%.') #display accuracy of model

    #plot 2: viz the data w/ ML processing
    cm = confusion_matrix(y_test, y_hat_test) #plots FP,FN,TP,and TN
    cm_dis = ConfusionMatrixDisplay(confusion_matrix= cm, display_labels = mod.classes_) 

    fig1,axes1 = plt.subplots()
    cm_dis.plot(ax=axes1)

    axes1.set(title = 'Post-ML Analysis: Legendary MLP Confusion Matrix')
    fig1.savefig('Confusion Matrix')
    print('\nConfusion matrix generated! Please see \'Confusion Matrix\' to view the results.')


if __name__ == '__main__':
    main()
