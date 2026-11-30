# 權重初始化實驗程式導讀

這份導讀帶你**照程式執行的順序**，一步一步認識每個檔案。每一步都列出：這個檔案的目的、先看哪幾行、每個函式的輸入／輸出／意義，以及容易被問到的陷阱。原始專案說明見 [README.md](README.md)。

> 符號說明：**【程式事實】** 直接讀程式碼可確認；**【論文】** 出自 Boulila et al. (2024)；**【推論】** 本組判斷，尚未實驗驗證。
> 行號連結（例如 [init.py#L23](init.py#L23)）以 2026-11-28 的程式為準，程式修改後行號可能偏移。

---

## 0. 目前進度與實驗設計

| 項目 | 內容 |
|---|---|
| 模型 | MobileNetV2 |
| 比較的初始化 | He（`he`）、Xavier（`xavier`）、Proposed（`custom`） |
| 資料集 | UC-Merced（已完成）、AID（已完成）、PatternNet（進行中） |
| 共同設定 | batch size 32、learning rate 1e-4、100 epochs、同一份 80/20 切分 |
| 每組次數 | 各訓練 1 次，**沒有固定訓練隨機種子** |
| 硬體 | Windows 11、i5-14400F、16 GB RAM、GTX 1080（8 GB） |

三組指令只更換 `--weight_init`：

```cmd
python run.py --dataset_name ucmerced --model_name mobilenet_v2 --weight_init custom --train --eval --epochs 100 --batch_size 32 --learning_rate 0.0001
```

`--dataset_name` 可換成 `aid` 或 `pattern`（PatternNet 的程式名稱是 `pattern`，不是 `patternnet`）。

### 本組對原始程式的修改（git commit `2002b60`）

| 檔案 | 修改 | 原因 |
|---|---|---|
| [datasets.py](datasets.py) | AID 路徑改為 `AID/data` | 解壓後類別資料夾在 `data` 底下 |
| [datasets.py](datasets.py) | PatternNet 路徑改為 `PatternNet/PatternNet/images` | 解壓後類別資料夾在兩層之下 |
| [datasets.py](datasets.py) | `_get_data()` 加入 `image_size` 參數 | 原程式沒有把 `image_size` 傳進去，前處理會出錯 |

除此之外，訓練、初始化、評估的程式都**沒有改動**，保持與作者公開程式一致。

---

## 1. 閱讀路線圖

| 步驟 | 檔案 | 一句話目的 | 為什麼這時候讀 |
|---|---|---|---|
| 1 | [run.py](run.py) | 命令列入口，把參數交給 `main()` | 先知道一次實驗由哪些參數決定 |
| 2 | [main.py](main.py) | 組裝一次實驗：資料、模型、Loss、Optimizer、訓練、存檔 | 整個流程的骨架 |
| 3 | [datasets.py](datasets.py) | 切分資料、前處理、建立 DataLoader | 資料怎麼進模型 |
| 4 | [networks.py](networks.py) | 建立預訓練模型、呼叫初始化、替換分類層 | 模型長什麼樣 |
| 5 | [init.py](init.py) | **三種初始化公式（論文核心）** | 老師最可能問的地方 |
| 6 | [training.py](training.py) | 訓練迴圈、驗證、評估、彙總 | Loss、Optimizer、怎麼選模型 |
| 7 | [utils.py](utils.py) | 由混淆矩陣算 Precision、Recall、F1 | 指標怎麼來 |
| 8 | [vis.py](vis.py) | 選用的畫圖工具（有 bug） | 最後看，實際改用 `analysis/` |
| 9 | [analysis/](analysis) | 本組新增的分析程式 | 畫收斂曲線、重算指標、統計資料集 |

### 執行一次指令時的呼叫順序

```text
python run.py --dataset_name ucmerced --model_name mobilenet_v2 --weight_init custom --train --eval --epochs 100 --batch_size 32
  └ run.py 解析參數
     └ main()                                   ← main.py
        ├ RemoteSensingDataset()                ← datasets.py：切分資料、建立 train/val DataLoader
        ├ pretrained_network()                  ← networks.py：載入 ImageNet 權重
        │   └ initialize_weight()               ← init.py：重設 Conv2d、Linear 權重
        │   └ 換上新的分類層（PyTorch 預設初始化）
        ├ CrossEntropyLoss、SGD(momentum 0.9)、StepLR（建立但未使用）
        ├ train()                               ← training.py：100 epochs，保留驗證準確率最高的權重
        ├ torch.save、to_csv                    ← 存 .pt 與 history.csv
        └ evaluate()                            ← training.py + utils.py：Accuracy、P、R、F1
```

### 整體架構與資料流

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
    M --> Q["analysis/ 收斂曲線與指標"]
```

### 一批圖片如何變成訓練結果？（以 UC-Merced 為例）

| 階段 | 輸入 | 輸出與意義 |
|---|---|---|
| 資料切分 | 每類一個資料夾，共 2,100 張 TIFF | `data/splitted/ucmerced/train` 1,680 張、`val` 420 張。seed 1998。已有切分資料夾時直接重用 |
| 讀圖與轉換 | 圖片檔、類別資料夾 | `ImageFolder` 依類別名稱字母順序編號 0–20。縮放為 224 × 224、轉成張量、Normalize 到 [−1, 1]。訓練圖片會隨機水平翻轉 |
| 組批 | 圖片張量與整數標籤 | 圖片形狀 `[B, 3, 224, 224]`、標籤形狀 `[B]`。每個 epoch 53 個訓練批次（52 × 32 + 16）、14 個驗證批次 |
| 前向傳播 | 一批圖片、目前權重 | 輸出 `[B, 21]` 的 logits，每張圖 21 個類別分數，最高分即預測類別 |
| 反向傳播 | logits 與正確標籤 | `CrossEntropyLoss` 算損失 → `loss.backward()` 算梯度 → `optimizer.step()` 用 SGD 更新權重 |
| 驗證 | 更新後的模型、420 張驗證圖 | eval 模式、不更新權重。答對張數 ÷ 420 = `val_accuracy` |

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

---

## 步驟 1　[run.py](run.py)：命令列入口

**目的**：把命令列文字參數轉成 `args`，再決定要呼叫 `main()`（訓練／評估）或 `evaluation_summary()`（彙總）。

**先看**：參數定義 [run.py#L14](run.py#L14)–[#L32](run.py#L32)；分派 [run.py#L39](run.py#L39)、[#L41](run.py#L41)。

| 參數 | 預設 | 意義 |
|---|---|---|
| `--dataset_name` | `ucmerced` | `ucmerced`、`aid`、`pattern`、`ksa` |
| `--model_name` | `mobilenet_v2` | 本實驗用 `mobilenet_v2` |
| `--weight_init` | `custom` | `he`、`xavier`、`custom`（＝Proposed） |
| `--image_size` | 224 | 縮放尺寸 |
| `--train`、`--eval` | False | **一定要寫出來**，否則程式只印提示就結束 |
| `--epochs`、`--batch_size`、`--learning_rate` | 100、**16**、1e-4 | batch size 預設是 16，本實驗用指令改成 32 |
| `--save`、`--overwrite`、`--printing` | True | `default=True` 搭配 `store_true`，**永遠是 True，無法關閉** |
| `--eval_summary`、`--avg_num` | False、10 | 另外呼叫 `evaluation_summary()`，「評估 10 次取平均」就是這裡 |

**陷阱**
- `--weight_init` 的說明文字寫「輸入其他名稱就會用 Proposed」，**這是錯的**。[init.py#L127](init.py#L127) 遇到未知名稱會直接 `raise ValueError`。只有 `custom` 才是 Proposed。

**自我檢查**：如果指令只寫 `--eval` 沒寫 `--train`，會評估哪個模型？（答案見步驟 2）

---

## 步驟 2　[main.py](main.py)：組裝一次實驗

**目的**：`main()` 把資料、模型、Loss、Optimizer 組起來，執行訓練、存檔與評估。

**先看**：函式定義 [main.py#L14](main.py#L14)；存檔路徑 [#L25](main.py#L25)–[#L26](main.py#L26)；建立元件 [#L45](main.py#L45)–[#L52](main.py#L52)。

`main(dataset_name, model_name, init_name, train_opt, eval_opt, save, overwrite, image_size, batch_size, learning_rate, epochs, printing, return_acc)`

| 步驟 | 程式 | 輸出／意義 |
|---|---|---|
| 存檔路徑 | [#L25](main.py#L25)、[#L26](main.py#L26) | `results/checkpoints/<資料集>-<模型>-<初始化>-epochs-<E>-best-model.pt`、`results/log/<同上>-history.csv`。同名會被覆蓋 |
| 建資料 | `RemoteSensingDataset(...)` | DataLoader、張數、類別名稱（步驟 3） |
| 選裝置 | [#L45](main.py#L45) | 有 CUDA 用 `cuda:0`，否則 CPU |
| 建模型 | [#L47](main.py#L47) `pretrained_network(...)` | 已初始化的模型（步驟 4、5） |
| Loss | [#L50](main.py#L50) `CrossEntropyLoss()` | 每張圖 $\ell=-\ln p_{\text{正確類別}}$，batch 內取平均 |
| Optimizer | [#L51](main.py#L51) `SGD(lr=1e-4, momentum=0.9)` | **【論文】§5.2 與作者 README 寫 Adam，這裡不同** |
| 學習率排程 | [#L52](main.py#L52) `StepLR(step_size=7, gamma=0.1)` | **建立了，但 `train()` 從未呼叫 `scheduler.step()`，學習率全程固定 1e-4** |
| 訓練與存檔 | `train()` → `torch.save` → `to_csv` | 存下的是**驗證準確率最高那一回**的權重 |
| 評估 | [#L69](main.py#L69) `evaluate()` | 印出 Accuracy、Precision、Recall、F1、Loss |

**陷阱**
- **只下 `--eval` 不下 `--train`**：程式會重新建立並初始化一個模型直接評估，**不會讀取已存的 .pt**，結果沒有意義。要評估已訓練的模型，請用 `analysis/eval_checkpoints.py`。
- `return_acc=True` 但沒有訓練時，`history` 不存在會出錯（命令列不會用到）。

---

## 步驟 3　[datasets.py](datasets.py)：資料切分與 DataLoader

**目的**：確保資料已切成 train／val，建立前處理與 DataLoader。

**先看**：類別定義 [datasets.py#L14](datasets.py#L14)；前處理 [#L82](datasets.py#L82)–[#L91](datasets.py#L91)；DataLoader [#L106](datasets.py#L106)；切分 [#L130](datasets.py#L130)。

| 方法 | 輸入 | 輸出 | 意義與細節 |
|---|---|---|---|
| `__init__`（[#L15](datasets.py#L15)） | 資料集名稱、batch size、影像尺寸 | 物件，含 `dataloaders`、`dataset_sizes`、`classes` | 依名稱設定原始資料夾與切分資料夾路徑 |
| `_get_data`（[#L76](datasets.py#L76)） | batch size、影像尺寸 | train／val DataLoader、張數、類別 | 若 `train` 資料夾不存在就先呼叫 `_split()`（[#L78](datasets.py#L78)） |
| 前處理 train（[#L82](datasets.py#L82)） | 影像 | 張量 `[3, 224, 224]` | Resize(224, 224) → **隨機水平翻轉** → ToTensor → Normalize(0.5, 0.5) |
| 前處理 val（[#L88](datasets.py#L88)） | 影像 | 張量 | 同上，但**沒有翻轉** |
| `ImageFolder`（[#L96](datasets.py#L96)） | 類別資料夾 | （影像, 標籤） | 資料夾名稱依字母排序編號 0, 1, 2… |
| `DataLoader`（[#L106](datasets.py#L106)） | 資料集 | 批次 | `shuffle=True`、`num_workers=2`；**驗證集也會打亂順序**（不影響準確率） |
| `_split`（[#L120](datasets.py#L120)） | 原始資料夾 | `data/splitted/<名稱>/train`、`val` | `splitfolders` **每類各自**切 80/20，**seed 1998，是整份程式唯一的隨機種子** |
| `_download`、`_unzip` | 網址、壓縮檔 | 解壓後資料夾 | 下載那一行已被註解，需自行放好壓縮檔或資料夾 |

Normalize(0.5, 0.5)：$x'=\dfrac{x-0.5}{0.5}$，把像素從 [0, 1] 轉成 [−1, 1]。

**陷阱**
- 第 1 行 `from torch.cuda.random import seed` **只有匯入、從未呼叫**，不是設定種子。
- 實際檔案統計（`analysis/count_dataset.py`）：UC-Merced 有 44 張不是 256 × 256，但會被 Resize 成 224 × 224，不影響實驗。

---

## 步驟 4　[networks.py](networks.py)：建立模型

**目的**：建立 torchvision 預訓練模型 → 呼叫初始化 → 換成資料集類別數的分類層。

**先看**：[networks.py#L8](networks.py#L8)（函式）、[#L56](networks.py#L56)（初始化）、[#L74](networks.py#L74)–[#L81](networks.py#L81)（MobileNetV2 分支）。

`pretrained_network(model_name, n_classes, weight_initialization=None)` → 回傳可訓練的模型

| 順序 | 做什麼 | 細節 |
|---|---|---|
| 1 | 建立模型並載入 **ImageNet 預訓練權重** | `models.mobilenet_v2(weights='MobileNet_V2_Weights.DEFAULT')` |
| 2 | `initialize_weight(model, 方法)`（[#L56](networks.py#L56)） | 覆蓋**所有 Conv2d 與 Linear** 的權重；**BatchNorm 不動，保留預訓練值** |
| 3 | 想凍結特徵層 | 寫成 `param.require_grad = False`（[#L76](networks.py#L76)），少了 s，**沒有效果，所有層都會訓練** |
| 4 | 換分類層（[#L78](networks.py#L78)–[#L81](networks.py#L81)） | 把 `classifier[1]`（Linear 1280 → 1000）換成 Linear(1280 → C)。**新層在初始化之後才建立，用 PyTorch 預設初始化 U(±1/√1280)** |

### MobileNetV2 哪些層受初始化影響

| 層類型 | 數量 | 本實驗的初始權重 |
|---|---|---|
| Conv2d（含 17 個 depthwise） | 52 | ✓ He／Xavier／Proposed 重設（MobileNetV2 的卷積沒有偏置） |
| BatchNorm2d | 52 | ✗ 保留 ImageNet 預訓練的 γ、β、running mean／var |
| ReLU6、Pool、Dropout(0.2) | — | 無可學參數 |
| 原 Linear 1280 → 1000 | 1 | 被重設，但隨即被替換丟棄 |
| 新 Linear 1280 → C | 1 | ✗ PyTorch 預設初始化，三組相同 |

52 個 Conv2d 共 2,189,760 個權重，約占 21 類模型總參數（2,250,773）的 97.3%。**三組實驗唯一的差別就是這些權重的初始值。**

---

## 步驟 5　[init.py](init.py)：權重初始化（論文核心）

**目的**：依方法名稱，對每個 Conv2d、Linear 重新抽樣權重，並把偏置設 0。

**先看**：[init.py#L9](init.py#L9)（fan）、[#L23](init.py#L23)–[#L27](init.py#L27)（Proposed）、[#L43](init.py#L43)–[#L60](init.py#L60)（三個方法）、[#L108](init.py#L108)（`custom` 分派）、[#L127](init.py#L127)（未知名稱報錯）。

| 函式 | 輸入 | 輸出 | 意義 |
|---|---|---|---|
| `_to_fan(tensor)`（[#L9](init.py#L9)） | 權重張量 | `(fan_in, fan_out)` | fan_in = 第 1 維 × k × k；fan_out = 第 0 維 × k × k |
| `_custom_weight_initialization(tensor)`（[#L23](init.py#L23)） | 權重張量 | 原地改寫的張量 | **論文 Eq. (18)**：$a=\sqrt{2/\text{fan}_{\text{in}}}+\sqrt{2/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})}$，$W\sim U(-a,a)$ |
| `initialize_weight(model, 方法)`（[#L43](init.py#L43)） | 模型、方法名稱 | 無（原地修改） | 用 `model.apply()` 走過每一層，只處理 Conv2d、Linear |
| `xavier(m)`（[#L44](init.py#L44)） | 一層 | — | `xavier_uniform_`（gain = 1），$a=\sqrt{6/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})}$ |
| `he(m)`（[#L50](init.py#L50)） | 一層 | — | `kaiming_uniform_`（預設 a = 0，gain = √2），$a=\sqrt{6/\text{fan}_{\text{in}}}$ |
| `custom(m)`（[#L56](init.py#L56)） | 一層 | — | 呼叫 Eq. (18) |
| 其他（本實驗未用） | 一層 | — | `zeros`、`normal`、`random` 碰到沒有偏置的層會出錯；`zero` 算了矩陣卻沒寫回權重；`lecun` 沒有定義 |

### 公式與數值（三者都是 $U(-a,a)$，變異數 $=a^2/3$）

| 方法 | 半寬 $a$ | 變異數 | fan_in = 4、fan_out = 3 |
|---|---|---|---|
| He | $\sqrt{6/\text{fan}_{\text{in}}}$ | $2/\text{fan}_{\text{in}}$ | $a=1.225$，Var = 0.500 |
| Xavier | $\sqrt{6/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})}$ | $2/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})$ | $a=0.926$，Var = 0.286 |
| Proposed | $\sqrt{2/\text{fan}_{\text{in}}}+\sqrt{2/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})}$ | $a^2/3$ | $a=1.242$，Var = 0.514 |

**Conv2d 的 fan**：權重形狀 $C_{\text{out}}\times(C_{\text{in}}/g)\times k\times k$，所以 $\text{fan}_{\text{in}}=(C_{\text{in}}/g)\cdot k^2$、$\text{fan}_{\text{out}}=C_{\text{out}}\cdot k^2$。例如第一個 depthwise 層（32 通道、3×3、g = 32）：fan_in = 9、fan_out = 288，He 半寬 0.816、Xavier 0.142、Proposed 0.554。

**【推論】** 論文推導目標 Eq. (17) 是 $\text{Var}=2/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})$，照此修正半寬會得到 $\sqrt{6/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})}$，**與程式中的 Xavier 完全相同**；Eq. (18) 的實際變異數（例：0.514）不等於目標（0.286）。

---

## 步驟 6　[training.py](training.py)：訓練、驗證、評估、彙總

**目的**：執行訓練迴圈、每個 epoch 驗證一次並保留最佳權重；另提供評估與彙總函式。

### `train(model, criterion, optimizer, scheduler, dataset, device, num_epochs, printing)`（[#L18](training.py#L18)）

回傳 `(還原成最佳權重的模型, history)`；history 有 `epoch`、`loss`、`accuracy`、`val_loss`、`val_accuracy` 五欄。

| 步驟 | 程式 | 意義 |
|---|---|---|
| 訓練模式 | `model.train(True)`（[#L46](training.py#L46)） | 開啟 Dropout；BatchNorm 用當批統計量並更新 running 值 |
| 每個 batch | `zero_grad` → 前向 → loss → `backward()` → `optimizer.step()`（[#L54](training.py#L54)–[#L61](training.py#L61)） | 更新一次權重 |
| 累計 loss | `loss_train += loss.item()`（[#L63](training.py#L63)），再 `÷ 訓練張數`（[#L70](training.py#L70)） | **平均了兩次**，記錄值約比真實交叉熵小 batch size 倍 |
| 驗證 | `model.eval()`（[#L74](training.py#L74)），走完整個驗證集 | 不更新權重；**沒有包 `torch.no_grad()`**，多建了計算圖（浪費記憶體，不影響結果） |
| 選最佳 | `if avg_acc_val > best_acc`（[#L101](training.py#L101)） | 嚴格大於：平手時保留較早的 epoch |
| 回傳 | `load_state_dict(best_model_wts)`（[#L121](training.py#L121)） | 回傳**驗證準確率最高**那一回，不是最後一回 |

**loss 還原公式**（`analysis/analyze_history.py` 已實作）：

$$\text{平均交叉熵}=\text{記錄值}\times\frac{N}{\lceil N/B\rceil}$$

例：UC-Merced 第 1 個 epoch，$0.09647\times1680/53=3.058$，接近亂猜的 $\ln 21=3.045$。

**其他細節**：每個 batch 都呼叫 `torch.cuda.empty_cache()`（拖慢速度，不影響結果）；[#L69](training.py#L69) 的註解「* 2 as we only used half」是過時註解，程式並沒有乘 2；`scheduler` 傳進來但從未使用。

### `evaluate(model, criterion, dataset, device, printing)`（[#L125](training.py#L125)）

回傳 `(accuracy, precision, recall, f1, loss)`。在驗證集上累計混淆矩陣 `cm[真實, 預測]`（[#L150](training.py#L150)），交給 `performance_report`。

**bug**：傳入 `mode='Macro'`（[#L159](training.py#L159)），但函式只認小寫 `'macro'`，**實際回傳的是加權平均（weighted）**，不是論文說的 macro。

### `evaluation_summary(dataset_name, model_name, batch_size, avg_num, summary_save_path)`（[#L168](training.py#L168)）

寫出 `<資料集>-EVALUATION_SUMMARY.csv`。

- 找出符合名稱的所有 .pt（[#L170](training.py#L170)），**1 epoch 的試跑檔也會被算進去**。
- 每個模型在**同一驗證集**評估 `avg_num = 10` 次再平均（[#L197](training.py#L197)）。eval 模式、驗證集無隨機增強，**10 次結果完全相同，平均＝評估一次**；這不是 10 次訓練，無法提供標準差。
- 從 history.csv 取最佳 VA 與同一 epoch 的訓練準確率（[#L212](training.py#L212)）。

---

## 步驟 7　[utils.py](utils.py)：分類指標

| 函式 | 輸入 | 輸出 | 意義 |
|---|---|---|---|
| `cm_to_dict(cm, labels)`（[#L66](utils.py#L66)） | 混淆矩陣、類別名稱 | `{類別: 該列}` | 格式轉換 |
| `performance_report(cm, mode)`（[#L2](utils.py#L2)） | 上面的字典 | `[P, R, F1, 總數]` | 逐類計算後取 macro 或 weighted 平均 |

混淆矩陣的列＝真實類別、欄＝預測類別（[#L18](utils.py#L18)–[#L22](utils.py#L22)）：

$$P_k=\frac{TP_k}{\text{第 }k\text{ 欄總和}},\qquad R_k=\frac{TP_k}{\text{第 }k\text{ 列總和}},\qquad F1_k=\frac{2P_kR_k}{P_k+R_k}$$

**陷阱**：某一類從未被預測時，$P_k$ 的分母為 0，會得到 nan，F1 也變 nan。Macro Recall 就是論文的 AA（平均每類準確率）。

---

## 步驟 8　[vis.py](vis.py)：原作者的畫圖工具（建議不用）

| 函式 | 用途 | 問題 |
|---|---|---|
| `dist_plot`（[#L17](vis.py#L17)） | 多種初始化的驗證準確率曲線 | 以子字串篩選檔名，`epochs=1` 會選到所有檔案 |
| `progress_plot`（[#L41](vis.py#L41)） | 單一實驗的 train／val 曲線 | 沒給 `epochs` 時會取到檔名中的 `history.csv` 而出錯 |
| `cm_plot`（[#L56](vis.py#L56)） | 混淆矩陣熱圖 | 用了 `np` 卻沒有 import，執行會失敗 |

匯入 vis.py 時就會建立 `results/vis` 資料夾；`run.py` 不會呼叫本檔。

---

## 步驟 9　[analysis/](analysis)：本組新增的分析程式

| 程式 | 在哪跑 | 做什麼 | 輸出 |
|---|---|---|---|
| [count_dataset.py](analysis/count_dataset.py) | Windows（需資料集） | 統計每類張數、影像尺寸、檔案格式、切分是否一致 | `results/dataset_stats/` |
| [analyze_history.py](analysis/analyze_history.py) | Mac 或 Windows | 還原 loss 尺度、畫收斂曲線與泛化差距圖、計算收斂指標、對照論文表 5／表 6 | `results/analysis/` |
| [eval_checkpoints.py](analysis/eval_checkpoints.py) | Windows（需資料集、PyTorch） | 載入最佳 .pt 重新預測，算正確的 macro P／R／F1、kappa、混淆矩陣、McNemar 檢定 | `results/eval/` |
| [metrics_utils.py](analysis/metrics_utils.py) | — | 上面程式用的指標函式（已與 scikit-learn、scipy 核對一致） | — |
| [plot_slides.py](analysis/plot_slides.py) | Mac 或 Windows | 產生實驗簡報的所有圖：收斂曲線、與論文對照長條圖、斜率計算範例表與示意圖（需先跑 analyze_history.py） | `results/analysis/figures/` |
| [paper_table.csv](analysis/paper_table.csv) | — | 論文表 5（UC-Merced）、表 6（AID）、表 8（PatternNet）的數值 | — |

```cmd
python analysis\count_dataset.py
python analysis\analyze_history.py
python analysis\plot_slides.py
python analysis\eval_checkpoints.py --dataset_name ucmerced --model_name mobilenet_v2 --epochs 100
```

---

## 10. 已知問題總表

| # | 位置 | 問題 | 影響實驗結果嗎 |
|---|---|---|---|
| 1 | [main.py#L51](main.py#L51) | 用 SGD，論文寫 Adam | **會**，是與論文不同的主要原因之一 |
| 2 | [main.py#L52](main.py#L52) | StepLR 建立但從未 `step()` | 學習率固定 1e-4 |
| 3 | 全程式 | 只有切分有種子，初始權重、批次順序、翻轉、Dropout、cuDNN 都未固定 | **會**，每次結果不同 |
| 4 | [networks.py#L76](networks.py#L76) | `require_grad` 打錯字，凍結無效 | 所有層都訓練 |
| 5 | [networks.py#L78](networks.py#L78)–[#L81](networks.py#L81) | 新分類層在初始化後建立 | 分類層三組相同，未用 Proposed |
| 6 | [training.py#L63](training.py#L63)、[#L70](training.py#L70) | loss 平均兩次 | 只影響數值尺度，不影響曲線形狀與比較 |
| 7 | [training.py#L159](training.py#L159) | `'Macro'` 大小寫，實際回傳 weighted | 終端機印出的 P／R／F1 不是 macro |
| 8 | [utils.py#L20](utils.py#L20) | 某類未被預測時 Precision 為 nan | 準確率低時可能出現 |
| 9 | [training.py#L197](training.py#L197) | 同一模型評估 10 次取平均 | 平均＝單次，沒有統計意義 |
| 10 | [main.py](main.py) | 只下 `--eval` 不讀 checkpoint | 評估的是未訓練模型 |
| 11 | [run.py#L16](run.py#L16) | `--weight_init` 說明文字錯誤 | 輸入非 `custom` 的未知名稱會報錯 |
| 12 | [training.py#L74](training.py#L74) | 驗證沒有 `torch.no_grad()` | 只浪費記憶體 |
| 13 | [vis.py](vis.py) | 三個畫圖函式的 bug | 不影響訓練 |
| 14 | 資料切分 | 只有 train／val，無獨立測試集；選模型與報告用同一驗證集 | 結果可能偏樂觀 |

---

## 11. 老師可能問的實作細節

| 問題 | 回答 | 依據 |
|---|---|---|
| 初始化範圍怎麼算？ | 每層由權重形狀算 fan_in、fan_out，代入 Eq. (18)，從 U(−a, a) 抽樣 | [init.py#L9](init.py#L9)、[#L23](init.py#L23) |
| 哪些層被初始化？ | 52 個 Conv2d；BatchNorm 保留預訓練值；新分類層用 PyTorch 預設 | [networks.py#L56](networks.py#L56)、[#L78](networks.py#L78) |
| 是從頭訓練嗎？ | 卷積權重重新抽樣等於從頭學，但 BatchNorm 是 ImageNet 預訓練值，不是完全從零 | [networks.py](networks.py) |
| 用什麼 Optimizer？ | 程式 SGD（momentum 0.9）；論文 §5.2 與作者 README 寫 Adam | [main.py#L51](main.py#L51) |
| 學習率有衰減嗎？ | 沒有，StepLR 建立後從未呼叫 | [main.py#L52](main.py#L52) |
| Loss 是什麼？ | CrossEntropyLoss，論文沒寫 | [main.py#L50](main.py#L50) |
| 怎麼選最佳模型？ | 驗證準確率最高的 epoch；沒有測試集 | [training.py#L101](training.py#L101) |
| 有凍結層嗎？ | 程式想凍結，但打錯字沒生效 | [networks.py#L76](networks.py#L76) |
| 結果可重現嗎？ | 不行，只有切分固定 seed 1998 | [datasets.py#L130](datasets.py#L130) |
| 10 次平均是什麼？ | 同一模型、同一驗證集評估 10 次，結果相同 | [training.py#L197](training.py#L197) |
| 初始化會影響訓練時間嗎？ | 理論上不會，只改初始數值；論文表 4 三者時間也相同 | 【論文】Table 4 |

---

## 12. 正式訓練完成後怎麼讀結果

1. 確認每份 `*-epochs-100-history.csv` 有 100 筆，`epoch` 從 0 到 99。
2. 執行 `python analysis\analyze_history.py`，取得收斂曲線、最佳 VA 與所在 epoch、最後 10 個 epoch 的平均與斜率、達到共同門檻的 epoch 數，以及與論文的差距。
3. 執行 `analysis\eval_checkpoints.py`，取得正確的 macro P／R／F1、kappa、混淆矩陣，以及三種初始化兩兩之間的 McNemar 檢定。
4. 對照論文（MobileNetV2 的 VA）：

| 資料集 | He | Xavier | Proposed | 出處 |
|---|---|---|---|---|
| UC-Merced | 45.00% | 43.33% | 46.90% | 論文表 5 |
| AID | 35.10% | 34.35% | 35.75% | 論文表 6 |

5. 報告時說明與論文不同的設定：SGD（論文 Adam）、學習率不衰減、隨機性未固定且每組只跑 1 次、沒有測試集。

一句話說明這次復現：「我們用同一份資料切分與 MobileNetV2 架構，只更換初始化方法，比較 He、Xavier、Proposed 的收斂過程與最佳驗證準確率，並與論文表 5、表 6 對照。」
