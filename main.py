import pandas as pd
import GWCutilities as util

pd.set_option('display.max_columns', None)
pd.set_option('max_colwidth', None)

print("\n-----\n")

#Create a variable to read the dataset
df=pd.read_csv("heartDisease_2020_sampling.csv")

print("We will be performing data analysis on this Indicators of Heart Disease Dataset. Here is a sample of it: \n")

print(df.head())

#Print the dataset's first five rows


input("\n Press Enter to continue.\n")



#Data Cleaning
#Label encode the dataset
print("\nHere is a preview of the dataset after label encoding. \n")
df=util.labelEncoder(df,["HeartDisease","GenHealth","Smoking","AlcoholDrinking","AgeCategory","PhysicalActivity","GenHealth"])
print(df.head())


input("\nPress Enter to continue.\n")

#One hot encode the dataset

print(
    "\nHere is a preview of the dataset after one hot encoding. This will be the dataset used for data analysis: \n"
)
df=util.oneHotEncoder(df,["Sex","Race"])
print(df.head())

input("\nPress Enter to continue.\n")



#Creates and trains Decision Tree Model
from sklearn.model_selection import train_test_split
X=df.drop("HeartDisease", axis=1)
y=df["HeartDisease"]

X_train,X_test,y_train, y_test= train_test_split(X,y,random_state=42)


from sklearn.tree import DecisionTreeClassifier
clf=DecisionTreeClassifier(max_depth=7, class_weight="balanced")
clf=clf.fit(X_train,y_train)






#Test the model with the testing data set and prints accuracy score
test_predictions=clf.predict(X_test)
from sklearn.metrics import accuracy_score
test_acc=accuracy_score(y_test,test_predictions)
print("The accuracy with the testing data set of the Decision Tree is : " + str(test_acc))

#Prints the confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,test_predictions, labels=[1,0])
print("The confusion matrix of the tree is : ")
print(cm)


#Test the model with the training data set and prints accuracy score
train_predictions=clf.predict(X_train)
from sklearn.metrics import accuracy_score
train_acc=accuracy_score(y_train,train_predictions)
print("The accuracy with the training data set of the Decision Tree is : " + str(train_acc))



input("\nPress Enter to continue.\n")



#Prints another application of Decision Trees and considerations
print("\nBelow is another application of decision trees and considerations for using them:\n")





#Prints a text representation of the Decision Tree
print("\nBelow is a text representation of how the Decision Tree makes choices:\n")
util.printTree(clf,X.columns)

input("\nPress Enter to continue.\n")

# Prints how a Decision Tree can be used in another field
print("Decision Trees can be used in the movie industry to recommend films to users based on their viewing history and preferences.")
print("To ensure fairness, I would watch out for bias in the training data, such as overrepresentation of certain age groups or genres.")
print("I’d also be careful to ensure that less popular or diverse films are fairly considered, and that recommendations aren’t solely driven by popularity.")