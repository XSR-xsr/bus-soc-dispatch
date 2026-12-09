# 五城 SOC 预测计算

GitHub Pages 页面在浏览器内使用各城市已训练的参数计算。网页和 Node.js 接口共用仓库根目录的 inference.js，使用相同的树模型、GRU 特征、融合权重、出站遥测与区间时间。默认实测站序支持 25 辆车的去返程。

## 启动服务

在仓库根目录用 Node.js 18 或更高版本运行，无需安装 npm 依赖。

```sh
node backend/server.cjs
```

默认地址为 http://127.0.0.1:8766 。GET /api/cities 返回城市与车辆编号。POST /api/predict 接收 JSON，例如：

```json
{"city":"杭州","vehicle":6,"direction":0,"from":1,"to":3,"soc":76,"reserve":20}
```

站号从 1 开始，direction 为 0 表示去程，1 表示返程。接口按实测站序计算到站 SOC、区间里程、用时和调度建议。网页额外支持本机自定义站点。GitHub Pages 提供静态网页；需要 HTTP 接口时单独启动上述服务。

## 重新训练

training/fusion.py 包含 F18 特征、GRU 结构、训练和验证集融合权重选择。training/train.py 分城市训练 LightGBM 与 GRU，按每车时间顺序划分训练和验证片段，再导出五个模型。training/station_context.py 从原始报文构建出站遥测。training/extract_trips.py 提取往返 GPS 轨迹与推定停靠点。

在自备比赛数据环境中，将 SOC_DATA_ROOT 环境变量设置为比赛工程根目录。需要原有的“数据”目录（初赛、复赛及复赛验证车辆报文），以及“25车留一_F18融合验证_单程拆分/cache”下的“25车_样本索引.csv”和“25车_模型输入.npz”。公开仓库内的导出参数已足够运行预测。

```sh
python -m pip install -r backend/training/requirements.txt
python backend/training/extract_trips.py
python backend/training/train.py
```

仅重训一个城市时可附加城市名，例如 python backend/training/train.py 杭州。训练结果写入仓库根目录的 city0.js 至 city4.js。
模型或轨迹更新后，在仓库根目录执行 node backend/build-routes.cjs，生成浏览器按城市加载的 routes 资源。默认站间固定输入预先代入联合模型，SOC 仍在预测时参与计算。自定义站序按需加载完整模型。
