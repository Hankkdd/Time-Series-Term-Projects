'''
Problem 1. ARIMA model
For this problem, use the dataset US GDP.csv.
(a) We first need to examine whether the data has a unit root or not. Find the corresponding hypothesis
test, state its null hypothesis, do the test, and determine whether the unit root exists or not.
(b) Suppose we want to build an ARIMA(p, i, q) model on this data. How do you decide your (p, i, q)? State
your procedure and result.
(c) Based on your answer in (b), estimate the coefficient for the ARIMA model. Also, report the significance.
(d) After we fit the model, we would like to examine whether the model is reasonable by checking whether
the residual is white noise or not. How do you do this? And what’s your conclusion?
(e) Based on your estimated model, report your k-step ahead forecasting for k = 1 to 5 as well as their
confidence intervals.

'''

import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf   

# Load the dataset
data = pd.read_csv('./dataset/US GDP.csv')


# (a) Check for unit root using Augmented Dickey-Fuller test
result = adfuller(data['GDP'])
print("ADF Test Result:")
print('ADF Statistic:', result[0])
print('p-value:', result[1])

#ADF Statistic: 9.75665675345042
# p-value: 1.0

# (b) Determine (p, i, q) using ACF and PACF plots

diff_data = data['GDP'].diff().dropna()

print("一階差分結果")
result_diff = adfuller(diff_data)
print('ADF Statistic (diff):', result_diff[0])
print('p-value (diff):', result_diff[1])

## p-value (diff): 0.008 < 0.05, reject null hypothesis, no unit root after differencing
## i = 1

## Plot ACF and PACF for differenced data => determine p and q
plt.figure(figsize=(12, 6)) 
plt.subplot(2, 1, 1)
plot_acf(diff_data, ax=plt.gca(), lags=20)
plt.subplot(2, 1, 2)
plot_pacf(diff_data, ax=plt.gca(), lags=20)
plt.tight_layout()
plt.savefig('./results/ACF_PACF.png')

# 找 p 看 PACF：如果 PACF 在某個期數後「截斷 (Cut-off)」，而 ACF 呈現「緩慢衰減 (Tailing-off)」，這代表這是一個 AR 模型。
# 找 q 看 ACF：如果 ACF 在某個期數後「截斷 (Cut-off)」，而 PACF 呈現「緩慢衰減 (Tailing-off)」，這代表這是一個 MA 模型。

'''
 p 暫定 2 或 3 最多到 5
結論： 當 ACF 呈現緩慢衰減，而 PACF 有明確的截斷點時，這通常代表資料中沒有顯著的 MA (移動平均) 特徵。
因此，我們可以判定 q = 0。

p = 2 or 3  , i = 1, q = 0

ARIMA(2, 1, 0) or ARIMA(3, 1, 0) 都可以，後續會比較兩者的 AIC/BIC 來決定最終模型。

'''

# (c) Estimate ARIMA model coefficients

model = ARIMA(data['GDP'], order=(2, 1, 0))
model_fit = model.fit()

print("(c) ARIMA(2, 1, 0) Model Summary:")
print(model_fit.summary())

model_3 = ARIMA(data['GDP'], order=(3, 1, 0))
model_fit_3 = model_3.fit() 

print("(c) ARIMA(3, 1, 0) Model Summary:")
print(model_fit_3.summary())


# (d) Check if residuals are white noise

'''
什麼是殘差？ 殘差就是「實際的 GDP 變化量」減去「模型預測的 GDP 變化量」。
如果模型很棒，它應該會把所有能預測的規律都抓出來，剩下的殘差就只會是一堆毫無規律的隨機垃圾（這就是白噪音）。
檢定的假說設定：虛無假說 H0 ： 殘差是白噪音（殘差之間彼此獨立，沒有自我相關性）。
這正是我們希望看到的結果！
對立假說 H1 ： 殘差不是白噪音（殘差之間還有相關性，代表模型還漏掉了某些資訊）。
'''

'''
1. 執行 Ljung-Box 檢定，檢查殘差的自我相關性。
2. 繪製殘差的 ACF 圖（自我相關圖）以觀察是否所有落後期的相關係數皆落在 95% 信賴區間內。


Ljung-Box (L1) (Q):                   8.09   
Prob(Q):                              0.00

結論 :
1. 根據模型報表，Ljung-Box 檢定的 p-value 為 0.00，小於顯著水準 0.05，拒絕「殘差為白噪音」的虛無假說。
2. 從殘差的 ACF 圖中也可以觀察到，Lag 1 與 Lag 2 的自我相關係數超出了 95% 信賴區間的藍色邊界，
   證實殘差中仍殘留著未被模型捕捉的序列相關性。此外，殘差圖尾端出現劇烈波動，顯示變異數並不固定。
'''

# plot residuals
residuals = model_fit.resid
plt.figure(figsize=(12, 6)) 
plt.subplot(2, 1, 1)
plt.plot(residuals)
plt.title('Residuals')
plt.subplot(2, 1, 2)
plot_acf(residuals, ax=plt.gca(), lags=20)
plt.tight_layout()
plt.savefig('./results/residuals.png')


# (e) Forecasting k-steps ahead with confidence intervals

forecast_result = model_fit.get_forecast(steps=5)
forecast_means = forecast_result.predicted_mean.values
conf_int = forecast_result.conf_int(alpha=0.05).values

print("(e) Forecasting 1 to 5 steps ahead: ")

for k in range(1, 6):
    pred_value = forecast_means[k-1]
    lower_bound = conf_int[k-1, 0]
    upper_bound = conf_int[k-1, 1]
    print(f"Step {k}: Forecast = {pred_value:.2f}, 95% CI = [{lower_bound:.2f}, {upper_bound:.2f}]")



