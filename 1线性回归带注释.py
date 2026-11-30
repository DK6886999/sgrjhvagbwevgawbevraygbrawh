# 导入pandas库，用于数据读取与数据处理
import pandas as pd
# 导入matplotlib.pyplot，用于绘图
import matplotlib.pyplot as plt
# 导入数据集划分工具：将数据集划分为训练集、测试集
from sklearn.model_selection import train_test_split, KFold, cross_val_score
# 导入标准化工具，对特征做标准化处理
from sklearn.preprocessing import StandardScaler
# 导入线性回归模型LinearRegression
from sklearn.linear_model import LinearRegression
# 导入岭回归Ridge（L2正则）和Lasso回归（L1正则），两者的alpha都是正则化强度
from sklearn.linear_model import Ridge, Lasso
# 导入回归评价指标：均方误差、平均绝对误差、决定系数R2
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# ========== 多项式回归需要的工具 ==========
# 导入多项式特征生成器：把原始特征扩展成平方项、交叉项
from sklearn.preprocessing import PolynomialFeatures
# 导入管道工具：把"标准化→多项式→线性回归"三步串成一个整体
from sklearn.pipeline import make_pipeline

# 设置中文，解决matplotlib中文方框警告
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 读取D盘Lenovo\Desktop下的红酒数据集，r代表原始字符串，避免Windows路径转义报错
df = pd.read_csv(r"D:\Lenovo\Desktop\winequality-red.csv")

# 打印标题：缺失值统计
print("====缺失值统计====")
# 统计每一列的缺失值数量
print(df.isnull().sum())
# 删除含有缺失值的行
df = df.dropna()

# 筛选数据集中object字符串类型的列，即类别特征
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\n====类别型特征====")
# 判断是否存在类别特征并打印输出
print("类别列：", cat_cols if len(cat_cols) > 0 else "无，全部为数值特征")

# X为特征矩阵，去掉标签列quality；y为目标标签：红酒质量评分
X = df.drop("quality", axis=1)
y = df["quality"]

# 划分训练集与测试集，测试集占比20%，random_state固定随机种子保证每次运行结果一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 创建标准化对象
scaler = StandardScaler()
# 在训练集上学习均值、标准差并标准化，结果存到新变量，保留原始X_train给多项式用
X_train_sc = scaler.fit_transform(X_train)
# 测试集只用训练集的均值标准差做转换，不重新fit，防止数据泄露
X_test_sc = scaler.transform(X_test)

# ========== 一、线性回归==========
# 创建线性回归模型对象
# fit_intercept=True：显式声明要拟合截距项b（默认值就是True，这里写出来便于查看）
model = LinearRegression(fit_intercept=True)
# 使用标准化后的训练集训练模型
model.fit(X_train_sc, y_train)

# 打印截距和fit_intercept的设置状态，验证参数确实生效
print("\n====模型参数信息====")
print(f"fit_intercept 设置：{model.fit_intercept}")
print(f"拟合得到的截距 b：{model.intercept_:.4f}")
print(f"模型系数个数（对应{len(X.columns)}个特征）：{len(model.coef_)}")

# ========== 新增：普通线性回归特征系数打印 ==========
coef_df = pd.DataFrame({
    "特征": X.columns,
    "回归系数": model.coef_
})
coef_df = coef_df.sort_values("回归系数", ascending=False)
print("\n==== 线性回归特征系数（特征重要性）====")
print(coef_df)

# 对标准化后的测试集进行预测
y_pred = model.predict(X_test_sc)

# 计算均方误差MSE
mse = mean_squared_error(y_test, y_pred)
# 计算平均绝对误差MAE
mae = mean_absolute_error(y_test, y_pred)
# 计算决定系数R2
r2 = r2_score(y_test, y_pred)

print("\n====线性回归 测试集评价指标====")
print(f"MSE(均方误差)：{mse:.4f}")
print(f"MAE(平均绝对误差)：{mae:.4f}")
print(f"R2(决定系数)：{r2:.4f}")

# ========== 新增：K折交叉验证（5折KFold）==========
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train_sc, y_train, cv=kf, scoring="r2")
print("\n==== 线性回归 5折交叉验证 R2 ====")
print(f"每折R2：{cv_scores.round(4)}")
print(f"交叉验证平均R2：{cv_scores.mean():.4f}，标准差：{cv_scores.std():.4f}")

# ========== 图1：真实值 vs 预测值散点图 ==========
plt.figure(figsize=(6, 6))
# 绘制真实值-预测值散点图，alpha设置点透明度
plt.scatter(y_test, y_pred, alpha=0.5)
# 绘制理想预测虚线：红色虚线，线上代表预测值=真实值
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("真实红酒质量评分")
plt.ylabel("预测红酒质量评分")
# 用 $R^2$ 数学写法，避免SimHei缺少上标²的警告
plt.title(f"线性回归：真实值 vs 预测值  $R^2$={r2:.3f}")
plt.tight_layout()
plt.show()

# ========== 图2：预测误差分布直方图 ==========
error = y_pred - y_test
plt.figure(figsize=(6, 4))
# 绘制误差直方图，bins=30代表分成30个区间
plt.hist(error, bins=30, alpha=0.7, color="steelblue")
plt.xlabel("预测误差（预测值-真实值）")
plt.ylabel("样本数量")
plt.title("线性回归：预测误差分布直方图")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ========== 新增：残差图（残差 vs 预测值） ==========
plt.figure(figsize=(6, 4))
plt.scatter(y_pred, error, alpha=0.5)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("预测值")
plt.ylabel("残差（预测值-真实值）")
plt.title("线性回归：残差图")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ==================== 二、多项式回归====================
# 说明：degree=2 表示二次多项式，会把11个特征扩展成平方项和两两交叉项
# 管道顺序：标准化 → 生成多项式特征 → 线性回归，三步自动串联
poly_model = make_pipeline(
    StandardScaler(),
    # degree=2：多项式最高次数，决定曲线弯曲程度
    PolynomialFeatures(degree=2, include_bias=False),
    # fit_intercept=True：多项式模型同样拟合截距项
    LinearRegression(fit_intercept=True)
)

# 用原始训练集训练（管道内部会自己标准化，所以不传已经标准化的数据）
poly_model.fit(X_train, y_train)
# 用原始测试集预测
y_pred_poly = poly_model.predict(X_test)

# 打印多项式模型的截距，验证fit_intercept生效
poly_lr = poly_model.named_steps['linearregression']
print(f"\n多项式模型 fit_intercept：{poly_lr.fit_intercept}")
print(f"多项式模型截距 b：{poly_lr.intercept_:.4f}")

# 计算多项式回归的评价指标
mse_p = mean_squared_error(y_test, y_pred_poly)
mae_p = mean_absolute_error(y_test, y_pred_poly)
r2_p = r2_score(y_test, y_pred_poly)

# 查看特征扩展后的维度：11个特征 → 二次多项式多少个
n_features = poly_model.named_steps['polynomialfeatures'].n_output_features_
print(f"\n====多项式回归（2次）====")
print(f"特征维度：11 → {n_features}")
print(f"MSE(均方误差)：{mse_p:.4f}")
print(f"MAE(平均绝对误差)：{mae_p:.4f}")
print(f"R2(决定系数)：{r2_p:.4f}")

# 打印两种模型对比
print("\n====模型对比====")
print(f"线性回归    R2={r2:.4f}  MSE={mse:.4f}")
print(f"二次多项式  R2={r2_p:.4f}  MSE={mse_p:.4f}")
print(f"R2提升：{r2_p - r2:+.4f}")

# ========== 图3：线性回归 vs 二次多项式 对比图 ==========
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# 左子图：线性回归的预测效果
ax = axes[0]
ax.scatter(y_test, y_pred, alpha=0.5, s=18)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax.set_xlabel("真实红酒质量评分")
ax.set_ylabel("预测红酒质量评分")
ax.set_title(f"线性回归  $R^2$={r2:.3f}")

# 右子图：二次多项式的预测效果
ax = axes[1]
ax.scatter(y_test, y_pred_poly, alpha=0.5, s=18, color="darkorange")
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax.set_xlabel("真实红酒质量评分")
ax.set_ylabel("预测红酒质量评分")
ax.set_title(f"二次多项式  $R^2$={r2_p:.3f}")

plt.tight_layout()
plt.show()

# ==================== 三、Ridge / Lasso 正则化（alpha参数）====================
# alpha是正则化强度：alpha越大，对权重的惩罚越强，系数被压得越小

print("\n====Ridge回归（L2正则）不同alpha对比====")
print(f"{'alpha':<10}{'R2':<10}{'MSE':<10}")
best_ridge_r2 = -np.inf
best_ridge_alpha = None
for alpha in [0.01, 0.1, 1, 10, 100]:
    # 创建岭回归模型，alpha控制惩罚强度
    ridge = Ridge(alpha=alpha)
    # 用标准化后的训练集训练
    ridge.fit(X_train_sc, y_train)
    # 预测
    pred = ridge.predict(X_test_sc)
    r2_val = r2_score(y_test, pred)
    mse_val = mean_squared_error(y_test, pred)
    print(f"{alpha:<10}{r2_val:<10.4f}{mse_val:<10.4f}")
    if r2_val > best_ridge_r2:
        best_ridge_r2 = r2_val
        best_ridge_alpha = alpha

print("\n====Lasso回归（L1正则）不同alpha对比====")
print(f"{'alpha':<10}{'R2':<10}{'MSE':<10}{'非零系数个数':<14}")
best_lasso_r2 = -np.inf
best_lasso_alpha = None
for alpha in [0.01, 0.1, 1, 10]:
    # 创建Lasso模型，max_iter调大防止不收敛
    lasso = Lasso(alpha=alpha, max_iter=10000)
    # 训练
    lasso.fit(X_train_sc, y_train)
    # 预测
    pred = lasso.predict(X_test_sc)
    # 统计被保留下来（系数不为0）的特征个数
    nonzero = (abs(lasso.coef_) > 1e-6).sum()
    r2_val = r2_score(y_test, pred)
    mse_val = mean_squared_error(y_test, pred)
    print(f"{alpha:<10}{r2_val:<10.4f}{mse_val:<10.4f}{nonzero:<14}")
    if r2_val > best_lasso_r2:
        best_lasso_r2 = r2_val
        best_lasso_alpha = alpha

# ========== 新增：Ridge、Lasso最优alpha总结 ==========
print("\n==== Ridge & Lasso 最优参数总结 ====")
print(f"Ridge最优 alpha = {best_ridge_alpha}，对应测试集R2 = {best_ridge_r2:.4f}")
print(f"Lasso最优 alpha = {best_lasso_alpha}，对应测试集R2 = {best_lasso_r2:.4f}")
print("\n（提示：alpha越大惩罚越强；Lasso会把不重要特征的系数压成0，起到特征选择作用）")
