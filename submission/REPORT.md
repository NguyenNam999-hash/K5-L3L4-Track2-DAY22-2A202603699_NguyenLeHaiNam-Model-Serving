# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Nguyễn Lê Hải Nam - 2A202603699
Máy: Apple M1 Pro, 16 GB RAM, GPU tích hợp (Metal), macOS Darwin 27.0, không chạy app nặng khác · Engine + phiên bản: llama.cpp 1.1.1, build 12977 (llama-server, llama-bench, llama-perplexity)
Model: Qwen3-8B (GGUF Q4_K_M 4,68 GiB và Q8_0 8,11 GiB) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama-server b12977 với **Qwen3-8B-Q4_K_M**, `-np 2`, prompt đặt khối system + 18 tool cố định ở đầu (bố cục A). Ở SLO TTFT p95 ≤ 2 s, knee là **0,10** req/s (khoảng 6 request/phút) cho cả `-np 1`, `-np 2`, `-np 4`; `-np 2` được chọn vì cùng knee nhưng p95 TTFT tại 0,10 req/s thấp hơn `-np 1` gần 2,3 lần (0,80 s so với 1,83 s) và ITL chỉ tăng từ 46 lên 55 ms khi tải lên 0,15 req/s. Q4_K_M **qua** gate (KLD 0,0123; trùng token đầu 91,57 %; 24/30 câu tiếng Việt, bằng Q8_0) và decode nhanh hơn Q8_0 19 %.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-8B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.10 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

bytes/token = 2 (K và V) × layers × kv_heads × head_dim × 2 byte (f16). Qwen3-0.6B và 1.7B: 114.688 B (28 × 8 × 128); 4B và 8B: 147.456 B (36 × 8 × 128); 14B: 163.840 B (40 × 8 × 128). Ở `-c 4096`, Qwen3-8B cần 576,00 MiB; llama-server báo **576,0 MiB** với KV f16 và **306,0 MiB** với `-ctk q8_0 -ctv q8_0` (tính 306,00 MiB). Lệch **0,00 %** ở cả hai: Qwen3 là GQA thuần, không sliding window, không layer tuyến tính, nên công thức khớp tuyệt đối với số server cấp phát. KV q8_0 tiết kiệm 47 % (17/32 byte mỗi giá trị do block scale), đủ chỗ cho thêm slot nếu cần.

## 2 · Thứ tự prompt

Dự đoán trước khi đo (đọc `tools/server/server-context.cpp` b12977 sau khi chạy thử): A nhanh hơn B khoảng 40 lần vì 3k token đầu trùng khít; `--cache-reuse 256` **không** cứu B vì vòng reuse chỉ bỏ qua token thừa trong cache, còn token mới của prompt thì vẫn phải tính lại — một token giờ đã đổi sẽ chặn mọi khớp phía sau.

Đo 20 lượt, `-np 1`: TTFT trung vị A **364 ms** (cache_n 2.990, prompt_n 42), B **14.877 ms** (cache_n 14, prompt_n 3.018), B với `--cache-reuse 256` **15.003 ms** (cache_n 14). B chậm hơn A khoảng 41 lần; reuse 256 không đổi gì, đúng như dự đoán. `--trim-demo` cho thấy reuse dùng để làm gì: khi prompt mới **bỏ bớt** một đoạn đầu (cắt lịch sử) thay vì đổi một token, TTFT đi từ 14.923 ms xuống **201 ms** (prompt_n 1, cache_n 3.002). Kết luận: đặt giờ ở cuối prompt là điều kiện bắt buộc để prefix cache có tác dụng trong agent loop.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trong `submission/gate.json` **trước khi đo**: mean KLD ≤ 0,05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm % so với bản lớn nhất. Lý do: Q4_K_M phải gần như không phân biệt được với bản 8-bit, cho phép mất tối đa 1–2 câu trên 30.

Base KLD: **không có file base logits 16 bit** (GV phát theo lớp, và BF16 Qwen3-8B cần ~16 GB nên máy 16 GB không tính nổi). Vì vậy base logits được tính từ chính **Qwen3-8B-Q8_0** (8 chunk × 512 token, cùng `-c 512`, cùng `data/logix/kld_text.txt`). Hệ quả: KLD của Q4_K_M đo so với 8-bit, **thấp hơn** so với đo so với BF16, tức kết quả cửa 1 là cận dưới lạc quan — đọc bảng phải nhớ điều này.

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-8B-Q4_K_M | 4.68 | 24.0 ± 0.1 | 220 ± 1 | 0.0123 | 91.57 | 24 | qua |
| Qwen3-8B-Q8_0 | 8.11 | 20.1 ± 0.3 | 252 ± 2 | 0.0000 | 99.95 | 24 | qua |

Mỗi số tốc độ là 5 lần lặp của `llama-bench` (`-p 512 -n 128`), mean ± stddev. Quant **tăng tốc decode**: 20,1 → 24,0 t/s (+19 %) vì mỗi bước decode đọc ít trọng số hơn. Quant **không tăng tốc prefill**: pp512 còn giảm nhẹ 252 → 220 t/s (+/- ngoài nhiễu), vì prefill tính toán nhiều trên ma trận lớn và Q4_K_M phải dequantize trên đường đi — trên M1 Pro chi phí đó không bù lại được phần băng thông tiết kiệm. 30 câu tiếng Việt không phân biệt được hai bản (24/30 như nhau; 6 câu sai là lỗi suy luận, không phải lỗi lượng tử). Cửa 2 (needle ở 16k/32k) chưa đo — tuỳ chọn trong lab, bắt buộc trước khi ship thật.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Open-loop Poisson, 20 request mỗi mức, cùng seed 22 và cùng chuỗi đến cho mọi mức, warm-up 2 vòng cho **mọi** slot (llama.cpp giữ cache riêng từng slot), `ignore_eos` + `--n-predict 32`, `-c = 4096 × -np`.

Ladder tự chọn (0,5–3 × tốc độ một request chạy một mình ≈ 0,279–1,672 req/s) bắt đầu **trên** knee: ngay mức thấp nhất p95 đã 3,16 s, nên lần đo đầu không có knee nào. Đã đo lại bằng tay với 0,10 / 0,15 / 0,20 / 0,25 / 0,30 req/s.

| Tốc độ đến (req/s) | -np 1 p95 | -np 2 p95 | -np 4 p95 | ITL p50 (-np 1 / 2 / 4) |
|---|---|---|---|---|
| 0,10 | 1,83 s | **0,80 s** | **0,72 s** | 46 / 46 / 47 ms |
| 0,15 | 2,46 s | 2,26 s | 2,73 s | 46 / 55 / 77 ms |
| 0,20 | 2,84 s | 3,81 s | 7,56 s | 46 / 85 / 86 ms |
| 0,25 | 3,07 s | 4,56 s | 8,41 s | 46 / 86 / 94 ms |
| 0,30 | 3,46 s | 12,94 s | 18,76 s | 46 / 86 / 92 ms |

Knee (rate cao nhất còn dưới SLO): `-np 1` **0,10**, `-np 2` **0,10**, `-np 4` **0,10** req/s. Thêm slot **không** đẩy được knee lên, đúng như máy 0,6B của GV: mỗi request một mình đã mất 1,80 s (1,47 s decode 32 token + 0,37 s TTFT), nên với TTFT p95 ≤ 2 s gần như không còn chỗ cho hàng chờ, và khi hai slot chạy song song thì ITL tăng 46 → 86 ms, tức mỗi request lâu gấp đôi — số request xong mỗi giây gần như đứng yên (goodput max 0,219 / 0,127 / 0,104 req/s). Giá của việc thêm slot là ITL: 46 → 55 → 86 ms. Ở mức 0,10, `-np 2` và `-np 4` chỉ khác `-np 1` ở chỗ p95 TTFT thấp hơn nhiều (0,80 / 0,72 s so với 1,83 s), tức biên an toàn rộng hơn chứ không phải throughput cao hơn.

![Knee](../results/sweep.svg)

## Giới hạn

- **Base KLD là Q8_0, không phải BF16** (máy 16 GB không chứa nổi base 16 bit). KLD thật của Q4_K_M so với 16 bit sẽ cao hơn 0,0123, nên cửa 1 ở đây là cận dưới lạc quan; đừng dùng số này để so với báo cáo của nhóm đo với base BF16.
- Tập văn bản KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh) và chỉ 30 task tiếng Việt: đủ thấy lệch lớn, không đủ phân biệt chênh ±1 câu.
- Mỗi mức tải chỉ 20 request, p95 là giá trị thứ 19 nên răng cưa vài phần trăm giữa các mức là nhiễu, không phải xu hướng. Ladder bước 0,05 req/s, nên knee thật nằm trong khoảng 0,10–0,15; các `-np` hoà nhau ở độ phân giải này.
- Máy không quạt, nóng dần trong lúc đo: prefill Q4_K_M đo lúc nguội 220 t/s, có thể tụt thêm khi đo liên tục. Chỉ nên so các số trong cùng một lượt đo.
- Chỉ đo 2 bản quant (Q4_K_M, Q8_0); không đo BF16, không đo KV q8_0 trong sweep, không đo cửa 2 (needle 16k/32k), không đo `-np 8`. Model 8B Q4_K_M chiếm 4,68 GiB trên 16 GB RAM; nếu mở thêm app khác, số đo sẽ tệ hơn.
- Toàn bộ số trong báo cáo này lấy từ `results/*.json`; chạy lại trên máy khác (nhất là máy có GPU rời) sẽ ra knee khác, đó là mục đích của lab.
