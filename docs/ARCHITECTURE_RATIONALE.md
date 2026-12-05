# DiCo-NLI — Luồng suy nghĩ & Lý giải Kiến trúc

Tài liệu này ghi lại toàn bộ quá trình phân tích bài toán **SemEval-2027 Task 2 (DiCo-NLI)**, chẩn đoán lỗi từ baseline, lý do đề xuất từng bước nâng cấp kiến trúc, và bằng chứng thực nghiệm đối chiếu trên cả 4 tracks (xem số liệu đầy đủ tại [`experiment_summary.json`](experiment_summary.json)).

---

## 1. Bản chất bài toán & Chẩn đoán nút thắt ban đầu

Khi đọc dữ liệu trong `final_data/` và lỗi của baseline (`starter_kit/`), có 4 đặc điểm quyết định cách thiết kế mô hình:

1. **Cụm từ rất ngắn (Phrase-pair NLI):**
   - Trong Train Track 1 (3,042 dòng), `text1` và `text2` có trung vị **3.0 từ**, **80.1%** cặp có cả hai vế $\le 4$ từ (ví dụ: `British hospital` vs `hospital`, `'s war shrine visit` vs `'s shrine visit`, `stroke` vs `health problem`).
   - Vì câu vốn đã là 1 cụm từ đơn lẻ, việc dùng *constituency parsing* để chẻ tiếp thành nhiều NP con (như bài toán câu dài trong ConText-CIR) không phù hợp.
2. **Dữ liệu nhỏ và mất cân bằng lớp:**
   - Mỗi track đơn ngữ chỉ có **3,042** dòng train (1,760 decisions), trong đó `NEGATIVE_OTHER` chỉ chiếm **~15.7%** (478/3,042).
   - Ngoài ra, dữ liệu trích từ cụm từ tách khỏi ngữ cảnh câu gốc nên có nhiễu/mơ hồ ngữ cảnh (ví dụ trong Train Track 1 có cặp trùng `South Africans | South Africa` vừa mang nhãn `FORWARD_ENTAILMENT` vừa mang nhãn `NEGATIVE_OTHER`, cùng 50 dòng trùng lặp).
3. **Lỗi lớn nhất của baseline (`failures_epoch2.csv`):**
   - Baseline Cross-Encoder rất dễ mắc **lexical overlap bias**: thấy 2 cụm từ có chung từ khóa là đoán suy diễn (96/152 lỗi là `NEGATIVE_OTHER` bị đoán nhầm thành `FORWARD_ENTAILMENT`).
   - Ngược lại, thiếu tri thức từ vựng/đồng nghĩa khi tách khỏi ngữ cảnh (ví dụ `a candy bar` vs `a chocolate bar`, `fertilizer` vs `fertiliser plant blast`) khiến các ca `EQUIVALENCE` bị đoán nhầm thành `NEGATIVE_OTHER`.
4. **Yêu cầu tính nhất quán đảo chiều (`SoftCons`, `HardCons`):**
   - Trong `starter_kit/`, mô hình chỉ train từng dòng độc lập rồi trung bình 2 chiều `(A, B)` và `(B, A)` ở lúc inference (`symmetric=True`), chưa ép tính nhất quán ngay trong hàm mất mát hay cấu trúc mạng.
   - Các mẹo hậu xử lý dựa vào `pair_id` / `reverse_pair_id` (`twin_prior`, `joint_decode`) **không được sử dụng**, vì tập test ẩn có thể không cung cấp cặp đảo để tra cứu. Mọi đánh giá đều chấm độc lập từng dòng.

---

## 2. Lộ trình tiến hóa kiến trúc

### Bước 1 — V1: Paired-Batch Dual-Head + JS Consistency (`train_equivariant_ddp.py`)
- **Suy nghĩ:** Đưa cả `(text1, text2)` và `(text2, text1)` vào cùng một bước forward khi train; cộng thêm **2-bit directed entailment head** $(e_{1\to 2}, e_{2\to 1})$ để chia sẻ tín hiệu học giữa 4 lớp (`EQUIV=(1,1)`, `FWD=(1,0)`, `BWD=(0,1)`, `NEG=(0,0)`), kèm **JS Consistency Loss** giữa chiều thuận và chiều đảo + **Layer-wise LR Decay (LLRD `0.9`)**.
- **Kết quả (Dev Track 1):** `wF1` tăng từ `0.8340` (cũ `freeze-9`) lên **`0.8391`**.

### Bước 2 — V2: + ConText-CIR Attention Concept Pooling & Attention Consistency
- **Suy nghĩ:** Lấy tinh thần **training-time structural consistency** của ConText-CIR (nhưng không dùng parser ngoài): dùng attention của `[CLS]` ở tầng cuối để pool ra 2 vector khái niệm `(v1, v2)` trên span `text1` và `text2`, ghép thành **`[CLS, MeanPool, v1 - v2, v1 * v2]`** để bắt đồng thời độ tương đồng và hướng khác biệt, kèm **Attention Consistency Loss** (`L1` giữa phân phối attention trên cùng cụm từ ở 2 chiều) và giảm `neg_weight` từ `1.35` $\to$ `1.10`.
- **Kết quả (Dev Track 1):** `wF1` tăng lên **`0.8419`**, `soft_cons` từ `0.8989` $\to$ **`0.9350`**, `hard_cons` từ `0.8556` $\to$ **`0.8881`**.

### Bước 3 — $\mathbb{Z}_2$-Equivariant Even/Odd + R-Drop (`train_z2_equivariant_ddp.py`)
- **Phát hiện giới hạn của V2:**
  1. Cộng trực tiếp log-prob của `2-bit head` vào inference tạo ràng buộc hạng 1 ($P(\text{EQ})P(\text{NEG}) = P(\text{FWD})P(\text{BWD})$), làm rò xác suất khi `EQUIVALENCE` và `NEGATIVE_OTHER` cạnh tranh.
  2. Ép attention map của `(P, H)` và `(H, P)` giống hệt nhau có thể làm mờ modifier bất đối xứng (ví dụ *"British hospital"* $\to$ *"hospital"*).
- **Giải pháp ($\mathbb{Z}_2$ Subspace Decomposition):**
  - Encode 2 chiều với span-pooling tường minh $h^+ = [CLS, u_P, u_H, u_P - u_H]$ và $h^- = \text{Pool}(\text{Enc}(H, P))$.
  - Tách thành phần **Chẵn (Even):** $h_{\text{sym}} = \frac{1}{2}(h^+ + h^-)$ và $|h_{\text{anti}}| = \frac{1}{2}|h^+ - h^-|$ $\to$ đi qua `head_even` dự đoán `z_EQ`, `z_NEG`, `z_dir` (bất biến tuyệt đối khi đảo chiều).
  - Tách thành phần **Lẻ (Odd):** $h_{\text{anti}} = \frac{1}{2}(h^+ - h^-)$ $\to$ đi qua `OddMLP` (Linear không bias + `tanh`) dự đoán $\delta$, rồi gán `z_FWD = z_dir + δ`, `z_BWD = z_dir - δ`.
  - Giữ `2-bit entailment` làm **auxiliary loss chỉ lúc train** (`lambda_aux=0.25`) và thay consistency loss bằng **R-Drop** (`lambda_rdrop=0.5`).
- **Kiểm chứng toán học & thực nghiệm:** `max |logits(P, H) - rev(logits(H, P))| = 0.00e+00`. `wF1` tăng lên **`0.8438`** (Track 1), **`0.8277`** (Track 2), **`0.7888`** (Track 3).

```mermaid
flowchart LR
    IN["(P, H) & (H, P)"] --> ENC["Shared Backbone (LLRD=0.9)"]
    ENC --> POOL["Span Pool: CLS, uP, uH, uP-uH"]
    POOL --> EVEN["Even: h_sym, |h_anti| -> z_EQ, z_NEG, z_dir"]
    POOL --> ODD["Odd: h_anti -> OddMLP -> delta"]
    TEACH["Frozen Teacher T(P,H), T(H,P)"] --> TE["t_sym, |t_anti| (Even)"]
    TEACH --> TO["t_anti -> Linear no-bias (Odd)"]
    TE --> EVEN
    TO --> ODD
    EVEN --> OUT["z_BWD=z_dir-delta, z_EQ, z_FWD=z_dir+delta, z_NEG"]
    ODD --> OUT
```

### Bước 4 — Bổ sung Tri thức Từ vựng từ Frozen NLI Teacher (`--teacher_cache`)
- **Suy nghĩ (kế thừa từ `semeval2-baseline.ipynb`):** Fine-tune trên 3,042 dòng dễ làm model quên tri thức từ vựng gốc, hoặc checkpoint base không đủ rộng để biết các cặp đồng nghĩa/bao hàm hiếm.
- **Cách tích hợp giữ nguyên $\mathbb{Z}_2$:** Precompute xác suất 3 lớp NLI hai chiều `(t_fwd, t_rev)` từ teacher frozen, sau đó tách đúng chuẩn $\mathbb{Z}_2$:
  - `[t_sym || |t_anti|]` $\to$ MLP 32 chiều $\to$ nối vào `s_even`
  - `t_anti` $\to$ `Linear(3, 1, bias=False)` $\to$ cộng vào `delta`
  - Dùng `teacher_dropout = 0.3` lúc train để tránh ỷ lại vào teacher.
- **Kết quả đạt kỷ lục mới trên cả 3 track đơn ngữ:**
  - **Track 1 (EN)** với teacher `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`: **`0.8536`** `wF1` (`macro_f1 = 0.8351`, `NEGATIVE_OTHER` F1 nhảy từ `0.6550` $\to$ `0.6894`).
  - **Track 2 (ES)** với teacher `joeddav/xlm-roberta-large-xnli`: **`0.8298`** `wF1`.
  - **Track 3 (EU)** với teacher `joeddav/xlm-roberta-large-xnli`: **`0.7946`** `wF1` (`soft_cons = 0.9170`, `hard_cons = 0.8412`).

---

## 3. Các phát hiện thực nghiệm quan trọng khác

1. **Train riêng từng track vs Train chung 4 tracks:**
   - Trên **Tracks 1, 2, 3**, train riêng từng track thắng train chung từ **+1.16% đến +3.59% `wF1`**, vì tập gộp bị Track 4 chiếm 2/3 lượng mẫu (18,252 / 27,378 dòng) làm loãng phân bố đơn ngữ.
   - Riêng **Track 4 (Mixed)** hưởng lợi nhẹ từ việc gộp thêm dữ liệu đơn ngữ Tracks 1–3 trong kiến trúc V2 (`0.7591` vs `0.7549`).
2. **Thử nghiệm mô hình nhỏ (`ALBERT-base` 12M & `ALBERT-large` 18M):**
   - Mặc dù nhẹ tham số hơn rất nhiều (checkpoint 67–108 MB so với 1.06 GB của `mDeBERTa`), do **không có pretrain NLI** và **chỉ học tiếng Anh**, `albert-base-v2` chỉ đạt `0.7490` (Track 1), `0.6812` (Track 2), `0.6335` (Track 3), `0.5934` (Track 4); `albert-large-v2` đạt `0.7729` (Track 1) nhưng tốc độ train lại chậm hơn (~89.5s/epoch). Điều này chứng minh pretrain NLI đa ngôn ngữ là yếu tố then chốt với tập dữ liệu nhỏ.
