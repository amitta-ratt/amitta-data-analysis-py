#!/usr/bin/env python
# coding: utf-8

# Import Important Library: function.

# In[84]:


from statistics import *
import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
import calendar 
from datetime import datetime 
import sklearn 
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('config', "InlineBackend.figure_format = 'retina'")


# In[85]:


print(f'pandas version: {pd.__version__}')
print(f'numpy version: {np.__version__}')
print(f'seaborn version: {sns.__version__}')
print(f'sklearn version: {sklearn.__version__}')


# In[86]:


#Import data.
data = pd.read_csv("/Users/ami/Downloads/data.csv")


# EDA (Exploratory Data Analysis)

# In[87]:


#Check rows and columns of data.
data.shape


# In[88]:


#Check examples.
data.head()


# In[89]:


#Delete columns. 
data = data.drop(columns=['Unnamed: 0'])


# In[90]:


#After delete columns, check example again.
data.head(1)


# In[91]:


#Check all data
data


# In[92]:


#Check columns
list(data.columns)


# In[93]:


#Descriptive analysis
data.describe().round(2)


# In[94]:


#Check Data
data.info


# Data Preparation

# In[95]:


#Delete null data.
data = data[data["Country"].notnull()]
#Check data again.
data.shape


# In[96]:


data.info


# In[97]:


#Rename columns.
data = data.rename(columns = {"Item Type" : "Item_Type",
                             "Order Date" : "Order_Date"
                             })


# In[98]:


#Check column name.
list(data.columns)


# In[99]:


#Add "margin%" column.
data["%margin"] = ((data["Total Profit"] / data["Total Revenue"]) *100).round(2)


# In[100]:


#Check 2 Columns
data.head(2)


# In[101]:


#Set condition "if": If "margin" > 30 Return "good"; If "else" Return "bad" 
def if_condition(row):           
    if row["%margin"] > 30:      
        val = "good"       
    else:                         
        val = "bad"               
    return val                   


# In[102]:


#Create columns "dicision" that use function "if_condition"
data["dicision"] = data.apply(if_condition, axis=1) #axis = 1 is columns 


# In[103]:


data.head(2)


# In[104]:


#Plot graph scatter plot; x is 'Total revenue'and y is 'Total'
sns.lmplot(x = "Total Revenue", y = "Total Profit", data = data, ci= None)# CI = confident interval 
#The data total profit garph shows outliers.


# In[105]:


#Fide the cause by checking the Max of Total profit, which was found to be exponential(e).
#Higher than normal value.
data.loc[data['Total Profit'].idxmax()] 


# In[106]:


#Check Top 10.
data.sort_values("Total Profit", ascending = False).head(10)


# In[107]:


#Result is 8.750000*10^13 
print(8.750000*(10**13))


# In[108]:


#Delete Top 1 and Top 2, which is outlier.
data = data.drop(1500005)
data = data.drop(1500003)


# In[109]:


data.sort_values("Total Profit", ascending = False).head(3)


# In[110]:


#Check data again.
data.sort_values("Total Profit", ascending = True).head(3)


# In[111]:


#Check column "Total Revenue".


# In[112]:


#Total Revunue Top 5.
data.sort_values("Total Revenue", ascending = False).head(10)


# In[113]:


#Check "Min".
data.sort_values("Total Revenue", ascending = True).head(10)


# In[114]:


#Check "%margin": 1st row is correct but "Total Revenue - Total Cost" is wrong cuz "Unit Sold x Unit price" or "Unit Cost" not that much.
data.sort_values("%margin", ascending = False).head(10)


# In[115]:


data.sort_values("%margin", ascending = True).head(10)


# In[116]:


#Check data from below, "Total Revenue" - "Total Cost" is wrong and "Region" shows NaN. Then delete that all.
data.tail(10)


# In[117]:


#Find missing value (NaN or N/A): Total Revenue, Total Cost, Total profit and Margin.
data.isnull().sum()


# In[118]:


#Revised Total Revenue by calculate Unit Price x Unit Sold.
data["Total Revenue"] = (data["Units Sold"] * data["Unit Price"]).round(2) 
data["Total Cost"] = (data["Units Sold"] * data["Unit Cost"]).round(2)
data["Total Profit"] = (data["Total Revenue"] - data["Total Cost"]).round(2)
data["%margin"] = ((data["Total Profit"] / data["Total Revenue"]) *100).round(2)


# In[119]:


#Check data: No NaN.
data.info


# In[120]:


#Check Null Value again.
data.isnull().sum()


# In[121]:


#Add columns "year" extract from "Order_Date". 
data['year'] = pd.DatetimeIndex(data['Order_Date']).year


# In[122]:


#Add columns "month" extract from "Order_Date". 
data['month'] = pd.DatetimeIndex(data['Order_Date']).month


# In[123]:


#Change month name. 
data = data.replace({"month":{
    1 : "1.January",
    2 : "2.Febuary",
    3 : "3.March",
    4 : "4.April",
    5 : "5.May",
    6 : "6.June",
    7 : "7.July",
    8 : "8.August",
    9 : "9.September",
    10 : "10.October",
    11 : "11.November",
    12 : "12.December"
}})


# In[124]:


#Clean anomaly data already, then plot grap to check correlation.
sns.lmplot(x = "Total Revenue", y = "Total Profit", data = data, ci= None)


# In[125]:


#Sort Data 
data.sort_values("Total Profit", ascending = True) 


# In[126]:


#Descending "Total Profit"
data.sort_values("Total Profit", ascending = False)


# In[127]:


data.sort_values("Total Profit", ascending = False).head(3)


# In[128]:


#Data Analysis.
#Descending "%margin": [Region = Middle East] and [Country = Israel] is Max.
data.sort_values("%margin", ascending = False)


# In[129]:


#Sum "Total Profit".
Total_Amount = data["Total Profit"].sum().round(2)
Total_Amount


# In[130]:


#Middel East is the most margin, then how about the total profit
Middle_East_Amount = data["Total Profit"][data["Region"] == "Middle East and North Africa"].sum().round(2)
Middle_East_Amount


# In[131]:


print("Middle East มี Total Profit : " + str(Middle_East_Amount) + " บาท คิดเป็น : " + str(((Middle_East_Amount/Total_Amount).round(2))*100)+ "% ของทั้งหมด")


# In[132]:


#Summary data
data["Total Profit"][data["Country"] == "Iraq"].sum()


# In[133]:


# .count 
data["Total Profit"][data["Country"] == "Iraq"].count()


# In[134]:


# .max 
data["Total Profit"][data["Country"] == "Iraq"].max()


# In[135]:


# .min 
data["Total Profit"][data["Country"] == "Iraq"].min()


# In[136]:


# .mean 
data["Total Profit"][data["Country"] == "Iraq"].mean()


# In[137]:


# .apply(lambda x : "{:,}".format(x))
data["Total Profit"][data["Country"] == "Iraq"].apply(lambda x : "{:,}".format(x)) 


# In[138]:


#Groupby 
data.groupby(["year","month","Item_Type","Order ID"]).sum() 


# In[139]:


data.groupby(["month"])["Total Profit"].sum().round(2)


# In[140]:


#Check "Country" and "Item Type" by sum at "Total Profit".
data.groupby(["Country","Item_Type"])["Total Profit"].sum()


# In[141]:


#Use function round and , 
data.groupby(["Country","Item_Type"])["Total Profit"].sum().round(2).apply(lambda x : "{:,}".format(x))


# In[142]:


#Export to excel
export = data.groupby(["Country","Item_Type"])["Total Profit"].sum().round(2).apply(lambda x : "{:,}".format(x))
export.to_excel("file.xlsx") 


# Data Visulization

# In[143]:


#Scatter plot: If [X is Revenue] high, then [y is Profit] high
sns.scatterplot(x = "Total Revenue", y = "Total Profit", data = data)


# In[144]:


#Line plot: check trends of "Total Profit/month"
sns.lineplot(x = "month", y = "Total Profit", data = data)


# In[145]:


#Bar plot: Compare Total Profit each month.
sns.barplot(x = "month", y = "Total Profit", data = data)


# In[146]:


sns.barplot(x = "year", y = "%margin", data = data)


# In[147]:


sns.lineplot(x = "year", y = "%margin", data = data)


# In[148]:


sns.lineplot(x = "year", y = "%margin", hue =  "month",data = data)


# In[149]:


#Expand the graph 
sns.set(rc={'figure.figsize':(10,8.24)}) 


# In[150]:


sns.lineplot(x = "year", y = "%margin", hue =  "month",data = data)


# In[151]:


sns.barplot(x = "year", y = "%margin", data = data)


# In[152]:


sns.barplot(x = "year", y = "Total Profit", hue = "month",data = data)


# In[153]:


#Create "margin_top10"
margin_top10 = data.sort_values("%margin", ascending = False).head(10)
margin_top10


# In[154]:


#Plot again, the data is easier to understand.
sns.barplot(x = "Country", y = "Total Revenue",hue = "year",data = margin_top10)


# In[155]:


margin_top10["Total Revenue"]


# In[156]:


#Pie chart: Select color.
colors = ['gold', 'yellowgreen', 'lightcoral', 'lightskyblue']


# In[157]:


#Labels "Region': Middle East > 50%
plt.pie(margin_top10["Total Revenue"], labels=margin_top10["Region"], colors=colors, startangle=90,autopct='%1.1f%%')


# Machine Learning For bussiness: Prediction with Linear regression 

# In[158]:


#Import library.
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


# In[159]:


#Check version.
print(f'sklern version : {sklearn.__version__}')


# In[160]:


#Set model.
model = LinearRegression()
model


# In[161]:


#x (dependent); y (independaent); [[]] 2D Array
X = data[['Total Revenue','Total Cost']]
y = data['%margin'] 


# In[162]:


model.fit(X,y)


# In[163]:


#R-square: The more the better. But the result here is minimal. 
model.score(X,y)


# In[164]:


model.coef_ #slope.


# In[165]:


model.intercept_


# In[166]:


#prediction: x = 50000,20000
#If Revenue 50,000, Cost 20,000 then %margin?
model.intercept_ + (-3.38013701e-05* 50000)+(-4.75858163e-05*20000)


# Use sklearn 

# In[167]:


model.predict([[50000,20000]])


# In[168]:


#If 2 variables
model.predict([[50000,20000],[70000,60000]])


# In[169]:


#Predict
y_pred = model.predict(data[["Total Revenue","Total Cost"]]) #อันนี้เอา Columns Total มา Predict เลย
y_pred


# In[170]:


#Create columns "y_act": that is Actual Value, compare with Predict Value.
y_act = data[["%margin"]]


# In[171]:


#Check Mean Square error 
mean_squared_error(y_act, y_pred)


# In[172]:


#Check Root Mean Square error: Error +- to 9.00
mean_squared_error(y_act, y_pred) **0.5  


# In[173]:


data["model"] = model.predict(data[["Total Revenue","Total Cost"]])
data.head()


# In[174]:


#Descending 1000 data
margin_top1000_model = data.sort_values("%margin", ascending = False).head(1000)


# In[175]:


# Plot 2 graph: Model vs Actual, Actual=Pastel and Prediction=Dark.
f, ax = plt.subplots(figsize=(6, 15))
#Graph 1 Actual
sns.set_color_codes("pastel")
sns.barplot(x="year", y="%margin", data=margin_top1000_model,
            label="Actual", color="r")

#Graph 2 Model Prediction
sns.set_color_codes("muted")
sns.barplot(x="year", y="model", data=margin_top1000_model,
            label="Prediction", color="b")

# Add a legend and informative axis label
ax.set(ylabel="",
       xlabel="Actual Vs Prediction")
sns.despine(left=True, bottom=True)

