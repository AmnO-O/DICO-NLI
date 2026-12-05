# DiCo-NLI — Luồng suy nghĩ, Kiến trúc & Tài liệu tham khảo

Tài liệu này trình bày chi tiết quá trình phân tích bài toán **SemEval-2027 Task 2 (DiCo-NLI)**, các chẩn đoán từ dữ liệu và lỗi baseline, lý do toán học/thực nghiệm đằng sau từng nâng cấp kiến trúc, cùng nguồn tham khảo (số liệu đối chiếu đầy đủ xem tại [`experiment_summary.json`](experiment_summary.json)).

---

## 1. Phân tích bài toán & Dữ liệu

Qua khảo sát trực tiếp dữ liệu trong `final_data/` và bảng lỗi của baseline (`results/modernbert_track1_frozen/`), bài toán DiCo-NLI có 4 đặc thù cốt lõi:

1. **NLI ở mức cụm từ rất ngắn (Phrase-pair NLI):**
   - Thống kê trên Train Track 1 (`3,042` dòng): `text1` và `text2` đều có độ dài trung vị **3.0 từ** (mean 3.0, phân vị 95% $\le 5\text{--}6$ từ), và **80.1%** số cặp có cả hai vế $\le 4$ từ (ví dụ: `'s war shrine visit` vs `'s shrine visit`, `British hospital` vs `hospital`, `stroke` vs `health problem`).
   - Vì mỗi vế vốn đã là một cụm từ đơn lẻ (1 NP/VP/PP), việc áp dụng *constituency parsing* để chẻ nhỏ thêm thành nhiều NP con (như bài toán câu ghép dài trong ConText-CIR) không phù hợp.
2. **Dữ liệu nhỏ, lệch lớp và có nhiễu ngữ cảnh:**
   - Mỗi track đơn ngữ (Track 1 EN, Track 2 ES, Track 3 EU) chỉ có **3,042** dòng train (1,760 decisions); Track 4 (Mixed cross-lingual) có **18,252** dòng.
   - Nhãn `NEGATIVE_OTHER` chỉ chiếm **~15.7%** (478/3,042 ở train; 106/660 ở dev).
   - Do cụm từ bị tách khỏi câu gốc, một số cặp trở nên mơ hồ ngữ cảnh: trong Train Track 1 có **50** dòng trùng lặp hoàn toàn `(text1, text2, label)` và **1** cặp trùng `(text1, text2)` nhưng xung đột nhãn (`South Africans | South Africa` vừa mang `FORWARD_ENTAILMENT` ở `dico_phrasis_0000065`, vừa mang `NEGATIVE_OTHER` ở `dico_phrasis_0002985`). Điều này lý giải vì sao `label_smoothing = 0.05` là cần thiết.
3. **Hai dạng lỗi chính của Baseline (`failures_epoch2.csv`):**
   - **Lexical overlap bias:** thấy 2 cụm từ có chung từ khóa là đoán suy diễn (96/152 lỗi là `NEGATIVE_OTHER` bị đoán nhầm thành `FORWARD_ENTAILMENT`).
   - **Thiếu tri thức từ vựng / đồng nghĩa (catastrophic forgetting khi fine-tune):** các cặp như `a candy bar` vs `a chocolate bar`, `fertilizer` vs `fertiliser plant blast`, `television screen` vs `wall-mounted flat-screen TV` bị đoán nhầm thành `NEGATIVE_OTHER` dù checkpoint NLI gốc trước khi fine-tune vốn phân biệt được (như phân tích trong [`semeval2-baseline.ipynb`](../notebooks/semeval2-baseline.ipynb)).
4. **Tính nhất quán đảo chiều (`SoftCons`, `HardCons`) & Nguyên tắc đánh giá trung thực:**
   - Trong [`evaluation_functions/labels.py`](../evaluation_functions/labels.py), các nhãn `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `EQUIVALENCE` có phép đảo tất định (`FWD ↔ BWD`, `EQ ↔ EQ`), còn `NEGATIVE_OTHER` không có chiều đảo.
   - Chúng tôi **loại bỏ hoàn toàn** các mẹo hậu xử lý dựa vào `pair_id` / `reverse_pair_id` (`twin_prior`, `joint_decode` $\lambda=\infty$), vì tập test ẩn có thể không cung cấp thông tin ghép cặp. Mọi mô hình phải tự đảm bảo tính đối xứng trên **từng dòng đơn lẻ**.

---

## 2. Lộ trình tiến hóa kiến trúc

### Giai đoạn 1 — V1: Paired-Batch Dual-Head + JS Consistency ([`train_equivariant_ddp.py`](../scripts/train_equivariant_ddp.py))
- **Động lực:** Thay vì train từng dòng rời rạc như `starter_kit/` (`freeze-9 + symmetric`), đưa cả `(text1, text2)` và `(text2, text1)` vào cùng một bước forward để phạt trực tiếp sự mâu thuẫn hai chiều ngay lúc học.
- **Thiết kế:**
  - Dùng **2-bit directed entailment head** $(e_{1\to 2}, e_{2\to 1})$ ánh xạ 1-1 với 4 nhãn: `EQUIV=(1,1)`, `FWD=(1,0)`, `BWD=(0,1)`, `NEG=(0,0)`, giúp chia sẻ tín hiệu học giữa các lớp trên tập dữ liệu nhỏ.
  - Cộng **JS Consistency Loss** giữa `logits_fwd` và `rev(logits_rev)`, tối ưu với **Layer-wise Learning Rate Decay (`llrd = 0.9`)** trên toàn bộ 12 tầng thay vì đóng băng cứng 9 tầng dưới.
- **Kết quả (Dev Track 1):** `wF1` tăng từ `0.8340` (`starter_kit freeze-9`) lên **`0.8391`**.

### Giai đoạn 2 — V2: + ConText-CIR Attention Concept Pooling & Attention Consistency
- **Động lực:** Kế thừa tư duy *training-time structural consistency* của **ConText-CIR** (ép phân phối attention phải nhất quán giữa hai góc nhìn khi train, không cần parser ngoài lúc inference), kết hợp đặc trưng tương tác câu ngắn `[CLS, MeanPool, v1 - v2, v1 * v2]`.
- **Thiết kế:** Trích phân phối attention của `[CLS]` ở tầng cuối trên span `text1` và `text2` để tạo `v1, v2`; thêm **Attention Consistency Loss** (`L1` giữa trọng số attention trên cùng một cụm từ ở chiều thuận và chiều đảo); điều chỉnh `neg_weight` từ `1.35` $\to$ `1.10`.
- **Kết quả:** `wF1` đạt **`0.8419`** (`soft_cons = 0.9350`, `hard_cons = 0.8881` trên Dev Track 1), và khi train chung 4 tracks đạt **`0.7591`** trên Track 4 (cao nhất cho Track 4).

### Giai đoạn 3 — Exact $\mathbb{Z}_2$-Equivariant Even/Odd + R-Drop ([`train_z2_equivariant_ddp.py`](../scripts/train_z2_equivariant_ddp.py))
- **Hai hạn chế cấu trúc phát hiện ở V2:**
  1. Cộng trực tiếp `log_probs_2bit` vào `logits` lúc inference áp đặt ràng buộc độc lập hạng 1:
     $$P(\text{EQUIV})\, P(\text{NEGATIVE\_OTHER}) = P(\text{FORWARD})\, P(\text{BACKWARD})$$
     Điều này gây rò xác suất khi `EQUIVALENCE` và `NEGATIVE_OTHER` (ví dụ từ trái nghĩa) cạnh tranh nhau.
  2. Ép attention map của `(P, H)` và `(H, P)` khớp nhau có thể làm mờ tín hiệu modifier bất đối xứng (ví dụ `"British hospital"` $\to$ `"hospital"`).
- **Giải pháp toán học ($\mathbb{Z}_2 = \{I, \sigma\}$ Subspace Decomposition):**
  1. **Span-Aware Encoding:** Cho hai chiều $(P, H)$ và $(H, P)$ đi qua cùng backbone, lấy biểu diễn tách span tường minh:
     $$h^+ = \text{Pool}\big(\text{Enc}(P, H)\big) = \big[\text{CLS} \;\Vert\; u_P \;\Vert\; u_H \;\Vert\; (u_P - u_H)\big], \qquad h^- = \text{Pool}\big(\text{Enc}(H, P)\big)$$
  2. **Tách không gian Chẵn / Lẻ:**
     $$h_{\text{sym}} = \frac{1}{2}(h^+ + h^-), \qquad h_{\text{anti}} = \frac{1}{2}(h^+ - h^-)$$
     Khi đảo $(P, H) \leftrightarrow (H, P)$: $h_{\text{sym}}$ và $|h_{\text{anti}}|$ **bất biến**, còn $h_{\text{anti}} \mapsto -h_{\text{anti}}$ **đổi dấu**.
  3. **Full-rank $\mathbb{Z}_2$ Head:**
     - Phần **chẵn** $s_{\text{even}} = [h_{\text{sym}} \;\Vert\; |h_{\text{anti}}|]$ đi qua `head_even` sinh ra $z_{\text{EQ}}, z_{\text{NEG}}, z_{\text{dir}}$.
     - Phần **lẻ** $h_{\text{anti}}$ đi qua `OddMLP` gồm các tầng `Linear(..., bias=False)` và hàm kích hoạt lẻ `tanh` (đảm bảo $g(-x) = -g(x)$) để sinh ra $\delta = g_{\text{odd}}(h_{\text{anti}})$, sau đó:
       $$z_{\text{FWD}} = z_{\text{dir}} + \delta, \qquad z_{\text{BWD}} = z_{\text{dir}} - \delta$$
     - Kiểm tra thực tế bằng `verify_z2_equivariance()`: **`max |logits(P, H) - rev(logits(H, P))| = 0.00e+00`**.
  4. **Loss mới:** Chuyển 2-bit entailment thành **auxiliary BCE loss chỉ dùng lúc train** (`lambda_aux = 0.25`), bỏ `L_cons` và `L_attn_cc`, thay bằng **R-Drop** (`lambda_rdrop = 0.5`, KL đối xứng giữa 2 lượt dropout).
- **Kết quả:** Vượt V2 trên toàn bộ các track đơn ngữ: Track 1 **`0.8438`**, Track 2 **`0.8277`**, Track 3 **`0.7888`**.

### Giai đoạn 4 — Bổ sung Tri thức Từ vựng từ Frozen NLI Teacher (`--teacher_cache`)
- **Động lực (kế thừa nhóm A trong [`semeval2-baseline.ipynb`](../notebooks/semeval2-baseline.ipynb)):** Để chống quên tri thức từ vựng khi fine-tune trên 3,042 dòng, precompute ma trận xác suất NLI hai chiều `(t_fwd, t_rev)` (mỗi chiều 3 lớp `[entail, neutral, contra]`) từ một **teacher lớn frozen**.
- **Cách đưa vào mà vẫn giữ chuẩn $\mathbb{Z}_2$ (`max_diff = 0.00e+00`):**
  - Tính $t_{\text{sym}} = \frac{1}{2}(t_{\text{fwd}} + t_{\text{rev}})$ và $t_{\text{anti}} = \frac{1}{2}(t_{\text{fwd}} - t_{\text{rev}})$.
  - Đưa $[t_{\text{sym}} \;\Vert\; |t_{\text{anti}}|]$ qua MLP 32 chiều nối vào nhánh chẵn $s_{\text{even}}$, và đưa $t_{\text{anti}}$ qua `Linear(3, 1, bias=False)` cộng vào $\delta$.
  - Áp dụng cùng mặt nạ `teacher_dropout = 0.3` cho cả $t_{\text{sym}}$ và $t_{\text{anti}}$ lúc train để model không ỷ lại hoàn toàn vào teacher.
- **Kết quả kỷ lục trên cả 3 track đơn ngữ:**
  - **Track 1 (EN)** (`DeBERTa-v3-large` teacher): **`0.8536`** `wF1`, `0.8351` `macro_f1` (`NEGATIVE_OTHER` F1 nhảy từ `0.6550` $\to$ `0.6894`).
  - **Track 2 (ES)** (`XLM-R-large-xnli` teacher): **`0.8298`** `wF1`.
  - **Track 3 (EU)** (`XLM-R-large-xnli` teacher): **`0.7946`** `wF1` (`soft_cons = 0.9170`, `hard_cons = 0.8412`).

---

## 3. Tổng hợp các phát hiện thực nghiệm chính

1. **Train riêng từng track vs Train chung 4 tracks:**
   - **Tracks 1, 2, 3 (đơn ngữ):** Train riêng thắng train chung từ **+1.16% đến +3.59% `wF1`**, do tập gộp bị Track 4 chiếm 66.7% (18,252 / 27,378 dòng) làm loãng phân bố đơn ngữ.
   - **Track 4 (Mixed):** Train chung (V2) đạt **`0.7591`**, nhỉnh hơn train riêng (`0.7549`) nhờ được bổ sung dữ liệu đơn ngữ Tracks 1–3 làm cầu nối.
2. **Thử nghiệm mô hình nhỏ (`ALBERT-base` 12M & `ALBERT-large` 18M):**
   - Dù nhẹ tham số hơn `mDeBERTa` (~278M) rất nhiều (file checkpoint 67–108 MB vs 1.06 GB), do **chưa được pretrain trên NLI** và chỉ học tiếng Anh, `albert-base-v2` chỉ đạt `0.7490` (T1), `0.6812` (T2), `0.6335` (T3), `0.5934` (T4); `albert-large-v2` đạt `0.7729` (T1) và chậm hơn (~89.5s/epoch). Pretrain NLI đa ngôn ngữ vẫn là điều kiện cần cho tập dữ liệu nhỏ.

---

## 4. Nguồn & Tài liệu tham khảo (References)

1. **SemEval-2027 Task 2: DiCo-NLI** — Competition page & LREC 2026 pilot paper:
   - CodaBench: https://www.codabench.org/competitions/18038/
   - LREC 2026: https://lrec.elra.info/lrec2026-main-423
2. **PhrasIS** — *Phrase-level Inference Dataset* (cảnh báo: không dùng để train/pretrain nhằm tránh chồng lấn tập test):
   - DOI: https://doi.org/10.1093/jigpal/jzae037
3. **ConText-CIR** — Ý tưởng *Training-time Concept-Context Attention Consistency* (chỉ dùng cấu trúc khái niệm lúc train để nắn attention, bỏ parser lúc inference).
4. **R-Drop** — Liang et al., *"R-Drop: Regularized Dropout for Neural Networks"*, NeurIPS 2021 (KL đối xứng giữa hai lượt dropout).
5. **ALBERT** — Lan et al., *"ALBERT: A Lite BERT for Self-supervised Learning of Language Representations"*, ICLR 2020 (`albert/albert-base-v2`, `albert/albert-large-v2`).
6. **NLI-Pretrained Backbones & Teachers:**
   - `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`
   - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
   - `joeddav/xlm-roberta-large-xnli`
7. **Tài liệu & Notebook nội bộ trong repo:**
   - [`notebooks/mdeberta_best_error_analysis.ipynb`](../notebooks/mdeberta_best_error_analysis.ipynb) — Baseline `freeze-9 + symmetric`.
   - [`notebooks/semeval2-baseline.ipynb`](../notebooks/semeval2-baseline.ipynb) — Phân tích lỗi thiếu tri thức từ vựng và ý tưởng Frozen Teacher `A1L`.
   - [`scripts/build_multitrack_train.py`](../scripts/build_multitrack_train.py) — Xây dựng tập dữ liệu gộp Tracks 1–4.
