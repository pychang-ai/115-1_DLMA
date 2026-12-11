# 第 15 週｜生成對抗網路與物件偵測（2026/12/18）

- 對應教科書：CH11 Generative Adversarial Network＋CH12 Object Detection
- 教學內容：
  - 11-1／11-2 GAN → WGAN → WGAN-GP 的演進與梯度懲罰
  - 12-1 電腦視覺任務、12-4 實驗：YOLO v3 權重轉換與推論
  - 期末結案報告格式說明

## 隨堂作業

作業W15：用 YOLO v3 預訓練權重對自備的港區船舶照片推論，截圖 bounding box 並說明侷限

- 第 3 節自由練習時完成，貼到當週 Canva 答題卡自己學號末兩碼的卡片，下課前完成

## 作業W15 學習單（1 題）

**題目**：用下方的 `Lab12_colab_V1.ipynb`（課本 Lab12 的 TF2-Yolo3 專案，已改成能在 Colab 執行）下載 `yolov3.weights` 執行權重轉換，對你自備的 **3–5 張港區船舶照片**推論，截圖含 bounding box 與類別信心值，並用一段話說明 COCO 的 `boat` 類別在海事場景的表現與侷限。

**資料**：自備港區船舶照片 3–5 張；YOLO v3 COCO 預訓練權重（公開下載）。

**繳交物**：推論結果截圖（看得到框與信心值）＋侷限說明段落。

**評分要點（Pass／Fail）**：至少 3 張有框出結果；侷限說明有具體指出（例如小船漏偵、類別不夠細）。

## 本週 Colab

- [Lab11_colab_V3.ipynb — WGAN-GP（Colab 版，先上傳老師提供的 celeba_15k.zip）](https://colab.research.google.com/github/pychang-ai/MMSLAB-TF2/blob/master/Lab11_colab_V3.ipynb)　←　點開即用；上課先跑「快速展示」（10 個 epoch，GPU 約 5 分鐘），課本的 25 個 epoch（約 13 分鐘）課後再跑
- [Lab11_colab_V2.ipynb — 上一版：內容同 V3，但沒有快速展示](https://colab.research.google.com/github/pychang-ai/MMSLAB-TF2/blob/master/Lab11_colab_V2.ipynb)
- [Lab11_colab_V1.ipynb — 舊版：可以跑完，但訓練會發散，產生的圖只有雜訊，不是人臉](https://colab.research.google.com/github/pychang-ai/MMSLAB-TF2/blob/master/Lab11_colab_V1.ipynb)
- Lab11 課本原版是資料夾專案 https://github.com/KUASWoodyLIN/TF2-WGAN，在現在的 Colab 會出錯，上課請用上面的 Colab V3。
- [Lab12_colab_V1.ipynb — YOLO v3 物件偵測（Colab 版，自動下載課本專案並修正，上傳自己的照片推論）](https://colab.research.google.com/github/pychang-ai/MMSLAB-TF2/blob/master/Lab12_colab_V1.ipynb)　←　點開即用，**作業W15 用這一本**
- [Lab12_YOLO11_colab_V1.ipynb — 另一版：Ultralytics YOLO11（新一代 YOLO，安裝與推論都只要一行）](https://colab.research.google.com/github/pychang-ai/MMSLAB-TF2/blob/master/Lab12_YOLO11_colab_V1.ipynb)　←　點開即用，可以用同一批照片和 YOLO v3 比較
- Lab12 課本原版是資料夾專案 https://github.com/KUASWoodyLIN/TF2-Yolo3，在現在的 Colab 會出錯，上課請用上面的 Colab 版。

## 註解：小考 2（CH07–CH12）

見 [quizzes/README.md](../quizzes/README.md)。
