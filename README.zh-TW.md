# 權重初始化實驗程式導讀

這份導讀以 UC‑Merced × MobileNetV2 為例，對照論文第 3 節 Algorithm 1 與第 5.4.2 節表 5。原始專案說明見 [README.md](README.md)。

## 目前進度與實驗目的

已確認原始資料目錄、修正 `image_size` 傳參、驗證 GTX 1080 的 CUDA 運算，並跑完 Proposed 的 1 epoch 試跑。試跑在 420 張驗證圖中答對 32 張，確認讀圖、訓練、驗證和存檔流程。

目前進入正式比較。He、Xavier、Proposed 共用同一份資料切分、MobileNetV2 架構、batch size 32、初始學習率 0.0001 和 100 epochs。三組指令只更換 `--weight_init`。原程式沒有固定訓練隨機種子，因此每種方法跑一次時，結果也會受初始抽樣、資料順序和隨機翻轉影響。

```cmd
python run.py --dataset_name ucmerced --model_name mobilenet_v2 --weight_init custom --train --eval --epochs 100 --batch_size 32 --learning_rate 0.0001
```

`custom` 代表 Proposed。另兩組使用 `he` 與 `xavier`。每條指令會建立一個新的模型與最佳化器。

## 整體架構與資料流

```mermaid
flowchart TD
    A["CMD 實驗參數"] --> B["run.py 解析參數"]
    B --> C["main.py 組裝一次實驗"]
    D["原始圖片與類別資料夾"] --> E["datasets.py 切分或重用 train / val"]
    C --> E
    E --> F["ImageFolder 和 DataLoader 產生圖片批次與標籤"]
    E --> G["資料集類別數"]
    C --> H["networks.py 載入模型"]
    G --> H
    H --> I["init.py 重設既有 Conv2d 和 Linear 權重"]
    I --> J["networks.py 建立資料集專用分類層"]
    F --> K["training.py 訓練與逐輪驗證"]
    J --> K
    C --> K
    K --> L["最佳驗證權重與每輪歷程"]
    L --> M["main.py 寫出 PT 和 CSV"]
    L --> N["training.py 用最佳模型再評估"]
    F --> N
    N --> O["utils.py 從混淆矩陣計算指標"]
    O --> P["終端機輸出評估結果"]
    M --> Q["vis.py 選用的曲線與混淆矩陣"]
    M --> R["training.py 選用的 checkpoint 彙總"]
    B --> R
```

### 一批圖片如何變成訓練結果？

| 階段 | 輸入 | 輸出與意義 |
|---|---|---|
| 資料切分 | 每類一個資料夾，共 2,100 張 TIFF | `data/splitted/ucmerced/train` 有 1,680 張，`val` 有 420 張。seed 1998 用於切分。已有訓練目錄時會重用既有切分。 |
| 讀圖與轉換 | 圖片檔、類別資料夾 | `ImageFolder` 用類別名稱建立標籤索引。圖像縮放為 224 × 224、轉成張量並以三個通道的 mean 0.5、std 0.5 正規化。訓練圖片會隨機水平翻轉。 |
| 組批 | 圖片張量與整數標籤 | 圖片形狀為 `[B, 3, 224, 224]`，標籤形狀為 `[B]`。每個 epoch 有 53 個訓練批次、14 個驗證批次，最後一批可小於 32 張。 |
| 前向傳播 | 一批圖片與目前的模型權重 | MobileNetV2 輸出形狀為 `[B, 21]` 的 logits，每張圖有 21 個類別分數。最高分的索引是預測類別。 |
| 反向傳播 | logits 與正確標籤 | `CrossEntropyLoss` 產生損失，`loss.backward()` 計算梯度，`optimizer.step()` 用 SGD 更新權重。 |
| 驗證 | 更新後的模型、420 張驗證圖 | 驗證時使用 eval 模式，沒有更新權重。用正確張數除以驗證總張數得到 `val_accuracy`。 |

```mermaid
flowchart TD
    A["開始一個 epoch"] --> B["讀取下一批訓練圖與標籤"]
    B --> C["清空梯度、前向傳播、計算交叉熵"]
    C --> D["反向傳播、SGD 更新權重"]
    D --> E{"還有訓練批次？"}
    E -->|有| B
    E -->|已走完| F["切換到 eval 模式並走完整個驗證集"]
    F --> G["累計準確率和 loss，記錄本輪歷程"]
    G --> H{"驗證準確率高於目前最佳？"}
    H -->|是| I["複製目前模型權重"]
    H -->|否| J{"還有 epoch？"}
    I --> J
    J -->|有| A
    J -->|已走完| K["還原最佳權重並回傳模型與歷程"]
```

## 逐檔與函式導讀

### [run.py](run.py) · 命令列入口

| 區塊 | 輸入 | 輸出與用途 |
|---|---|---|
| `if __name__ == '__main__'`、`argparse` | CMD 的字串參數 | 轉成 `args`，包含資料集、模型、初始化、圖片尺寸、輪數、批次大小與學習率。 |
| 訓練與評估分派 | `--train` 或 `--eval` | 呼叫 `main()` 執行該組實驗。 |
| 彙總分派 | `--eval_summary`、`--avg_num`、`--summary_save_path` | 另外呼叫 `evaluation_summary()`，讀取磁碟上的 checkpoint。 |
| 儲存、覆蓋、列印旗標 | `--save`、`--overwrite`、`--printing` | 目前三者都是預設為 True 的 `store_true`，省略旗標仍會儲存、覆蓋及列印。 |

### [main.py](main.py) · 組裝實驗

| 區塊 | 輸入 | 輸出與用途 |
|---|---|---|
| `main(...)` | 資料集、模型、初始化名稱、訓練和儲存選項 | 建立資料集與模型，選擇 CUDA 或 CPU，建立交叉熵及 SGD，呼叫訓練和評估。一般由終端機與檔案提供結果。內部 `return_acc=True` 可在訓練後回傳最佳驗證準確率。 |
| 存檔路徑 | 資料集、模型、初始化、epochs | 組成 `results/checkpoints/<設定>-best-model.pt` 和 `results/log/<設定>-history.csv`。同名實驗預設會覆蓋。 |
| `--train --eval` | 同一組實驗設定 | 訓練函式回傳已還原最佳權重的模型，先存檔再交給評估。單獨使用 `--eval` 時，這條路徑會重新建模，程式沒有載入先前存下的 checkpoint。 |

### [datasets.py](datasets.py) · 路徑、切分、圖片批次

| 函式 | 輸入 | 輸出與用途 |
|---|---|---|
| `RemoteSensingDataset.__init__()` | 資料集名、batch size、image size、列印選項 | 設定資料路徑，建立含 `dataloaders`、`dataset_sizes`、`classes` 的物件。 |
| `_get_data(batch_size, image_size, printing)` | 批次大小、縮放尺寸、列印選項及物件路徑 | 確認切分資料，建圖像轉換與 `ImageFolder`，回傳 train/val 的 DataLoader、樣本數字典及類別清單。你修的兩行把 `image_size` 正確傳入本方法。 |
| `_split()` | `self.images_folder_path`、切分輸出路徑 | 必要時解壓，接著將影像複製到 train/val 目錄。比例是 80/20，seed 為 1998，無回傳值。 |
| `_unzip()` | `data/compressed/` 中對應的 ZIP | 解壓到 `data/uncompressed/`，無回傳值。已存在原始影像目錄時不會走到這一步。 |
| `_download()` | 物件設定的網址或 Google Drive ID | 分別使用 wget 或 gdown 寫入壓縮檔目錄。現有 `_split()` 中的呼叫被註解。 |

UC‑Merced 的輸入是 `data/uncompressed/UCMerced_LandUse/Images`。目前 AID 類別位在 `AID/data`，PatternNet 類別位在 `PatternNet/PatternNet/images`。跑這兩份前，需讓各自的 `images_folder_path` 對到類別所在層。PatternNet 的專屬分支名稱是 `pattern`。

### [networks.py](networks.py) · 建立模型與替換分類層

| 函式或區塊 | 輸入 | 輸出與用途 |
|---|---|---|
| `pretrained_network(model_name, n_classes, weight_initialization=None, **kwargs)` | 模型名稱、類別數、初始化名稱 | 回傳可執行前向傳播的 PyTorch 模型。先用 torchvision 建立預訓練模型，缺少快取時下載預訓練權重。 |
| 初始化呼叫 | 預訓練模型和非空的初始化名稱 | 將模型交給 `initialize_weight()` 原地改寫既有卷積層、線性層的權重。BatchNorm 不在這個函式的處理範圍。 |
| 分類層替換 | 模型最後一層的輸入維度、`n_classes` | 將 VGG/MobileNet 的最後一個線性層或 ResNet 的 `fc` 換成對應類別數的新層。MobileNetV2 在這個實驗輸出 21 類。新層建立於初始化呼叫之後，採用 PyTorch 預設初始化。 |
| 特徵層凍結設定 | 特徵層或整個模型的參數 | 程式寫的是 `require_grad`，PyTorch 使用 `requires_grad` 控制梯度，因此程式註解中的凍結沒有生效。 |

### [init.py](init.py) · 權重初始化

| 函式 | 輸入 | 輸出與用途 |
|---|---|---|
| `_to_fan(tensor)` | 權重張量 | 回傳 `(fan_in, fan_out)`。以張量第 1 維和第 0 維為基礎，卷積層再乘卷積核面積。 |
| `_custom_weight_initialization(tensor)` | 單層權重 | 原地把權重換成均勻分布的樣本，並回傳張量。 |
| `initialize_weight(model, initialization)` | 模型和初始化名稱 | 用 `model.apply()` 遞迴將所選方法套到各模組。只處理 `Conv2d` 和 `Linear`，直接更新模型，無回傳值。 |
| `_ZerO_Init(matrix_tensor)` | 權重前兩維提供的矩陣尺寸 | 回傳單位矩陣或由 Hadamard 矩陣推得的矩陣。這個分支需要 SciPy。 |

論文 Algorithm 1 的 Proposed 範圍為 `a = sqrt(2 / (fan_in + fan_out)) + sqrt(2 / fan_in)`。程式從 `Uniform(-a, a)` 抽起始權重，這是每層根據自己的權重形狀在訓練前做的一次初始化。

| 內部函式與選項 | 輸入 | 實際效果 |
|---|---|---|
| `he(m)` → `he` | 單個模組 `m` | Kaiming uniform。bias 存在時設為 0。 |
| `xavier(m)` → `xavier` | 單個模組 | Xavier uniform。bias 存在時設為 0。 |
| `custom(m)` → `custom` | 單個模組 | 套用上述 Proposed 公式。bias 存在時設為 0。 |
| `orthogonal(m)`、`constant(m)` | 單個模組 | 分別做正交初始化、權重固定為 0.1。bias 存在時設為 0。 |
| `zeros(m)`、`normal(m)`、`random(m)` | 單個模組 | 分別把權重和 bias 設為全零、常態或均勻抽樣。遇到沒有 bias 的層可能失敗。 |
| `sparse(m)` | 單個模組 | 權重做稀疏初始化，例程需要二維權重，直接套卷積層可能失敗。 |
| `zerO(m)` → `zero` | 單個模組 | 呼叫 `_ZerO_Init()`，但沒有將其回傳矩陣寫入權重。 |
| `lecun` 分支 | 模型與選項名稱 | 呼叫了未定義的 `lecun`。其他未知名稱會擲出 `ValueError`。 |

### [training.py](training.py) · 訓練、驗證、評估與彙總

| 函式 | 輸入 | 輸出與用途 |
|---|---|---|
| `train(model, criterion, optimizer, scheduler, dataset, device, num_epochs, printing)` | 完整的訓練組件與 train/val 載入器 | 回傳還原至最佳驗證權重的 `model` 和逐輪 `history`。歷程包含 `epoch`、`loss`、`accuracy`、`val_loss`、`val_accuracy`。 |
| `evaluate(model, criterion, dataset, device, printing)` | 要評估的模型、損失函式、驗證集與裝置 | 回傳四捨五入後的 Accuracy、Precision、Recall、F1、Loss。用驗證集的真實與預測標籤累計混淆矩陣。 |
| `evaluation_summary(dataset_name, model_name, batch_size, avg_num, summary_save_path)` | 名稱篩選、批次大小、評估次數、輸出路徑 | 載入符合條件的 checkpoint，重複評估同一份驗證集，並讀取歷程中的最佳驗證表現，寫出 `<DATASET>-EVALUATION_SUMMARY.csv`。符合條件的 1 epoch 試跑也會被納入。 |

最佳權重以歷程中的最高 `val_accuracy` 選取。彙總功能重複評估同一份權重，多個 seed 的變異需要多次獨立訓練。

### [utils.py](utils.py) · 分類指標

| 函式 | 輸入 | 輸出與用途 |
|---|---|---|
| `cm_to_dict(cm, labels)` | 混淆矩陣及類別名 | 回傳以類別為鍵、對應矩陣列為值的字典。 |
| `performance_report(cm, mode='macro', printing=False)` | 上述字典、平均方式、列印選項 | 從混淆矩陣逐類計算 Precision、Recall、F1、Support，可印出報表。回傳 macro 或 support-weighted 的三項指標與總樣本數。 |

混淆矩陣的列是真實類別、欄是預測類別。對角線是正確張數。每類 Precision 是對角值除以該欄總數，Recall 是對角值除以該列總數，F1 是兩者的調和平均。當某類沒有任何預測，Precision 的分母會是零，原程式可能產生 `nan` 並傳入 F1。訓練的 `val_accuracy` 仍可按正確張數除以總張數解讀。

### [vis.py](vis.py) · 選用繪圖

| 函式 | 輸入 | 輸出與用途 |
|---|---|---|
| `dist_plot(dataset_name, model_name, trained_epochs, filter_epoch)` | 資料集、模型、歷程總輪數、要顯示的前幾輪 | 從多份 CSV 畫各初始化方法的驗證準確率曲線，存 PNG 並顯示。檔名用子字串篩選，繪圖前應確認選到正確輪數。 |
| `progress_plot(dataset_name, model_name, init_name, epochs=None)` | 一組實驗的資料集、模型、初始化和輪數 | 讀一份 CSV，畫訓練與驗證準確率曲線，存 PNG 並顯示。建議明確傳 `epochs`，原版自動推定使用的檔名索引可能取到 `history.csv`。 |
| `cm_plot(dataset, model_name, init_name, epochs)` | 已建立的資料集物件及 checkpoint 的命名參數 | 重建模型、讀權重、用驗證標籤和預測算混淆矩陣，原意是將各列正規化並寫熱圖。目前使用了未匯入的 `np`，直接執行會在該處失敗。 |

圖表目錄是 `results/vis`，載入 `vis.py` 就可能建立它。繪圖另用 Matplotlib、Seaborn 和 scikit-learn，平常的 `run.py --train --eval` 不會呼叫本檔。

## 正式訓練完成後怎麼讀結果？

1. 確認三份 `ucmerced-mobilenet_v2-*-epochs-100-history.csv` 都有 100 筆，`epoch` 從 0 到 99。
2. 從每份 CSV 取最高 `val_accuracy`，記錄所在 epoch，並畫三條驗證準確率曲線。
3. 對照正式論文表 5 的 MobileNetV2 結果。He 的 VA 是 **45.00%**，Xavier 是 **43.33%**，Proposed 是 **46.90%**。差距用百分點表示。
4. 報告寫明目前公開程式用 **SGD、momentum 0.9**。建立的 `StepLR` 沒有在訓練迴圈執行 `scheduler.step()`，學習率維持 0.0001。作者 README 寫 Adam，期刊 §5.4.2 並未另外指定 UC‑Merced 的最佳化器。
5. 解讀其他指標時注意，`evaluate()` 傳入 `'Macro'`，`performance_report()` 只以小寫 `'macro'` 選擇等權平均，所以實際回傳的是加權平均。原程式的 loss 是把各批次平均交叉熵加總再除以樣本數，和標準的逐樣本平均交叉熵尺度不同。

可用一句話說明這次復現的設計：「我用同一份 UC‑Merced 切分和 MobileNetV2 架構比較三種初始化，記錄每輪驗證準確率，並將最佳驗證準確率和論文表 5 對照。」
