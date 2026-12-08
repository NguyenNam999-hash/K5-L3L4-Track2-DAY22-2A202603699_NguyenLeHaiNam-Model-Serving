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

Nếu được phép bật KV q8_0 (`-ctk q8_0 -ctv q8_0`), knee lên **0,25** req/s ở `-np 4` trong khi KLD gần như không đổi (xem mục Tuỳ chọn) — nên đo lại và cân nhắc trước khi ship.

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

## Tuỳ chọn (không chấm)

**Cửa 2 · needle-in-a-haystack.** Kim "mã đơn hàng LX-7731" giấu ở 60 % độ sâu trong văn bản LogiX lặp lại; độ dài đo bằng tokenizer thật của server (16.491 và 32.850 token). Cả bốn tổ hợp trả đúng mã:

| Bản | prompt token | TTFT | Kết quả |
|---|---|---|---|
| Q4_K_M | 16.491 | 113,9 s | LX-7731 |
| Q4_K_M | 32.850 | 309,2 s | LX-7731 |
| Q8_0 | 16.491 | 104,9 s | LX-7731 |
| Q8_0 | 32.850 | 1.162,6 s | LX-7731 |

Q8_0 ở 32k chậm gấp 3,8 lần Q4_K_M cùng độ dài: 8,11 GiB trọng số + 4,6 GiB KV trên 16 GB RAM nên chạm swap. Không bản nào trượt needle, nhưng KLD và 30 task tiếng Việt cũng không phân biệt được hai bản, nên chưa có bằng chứng Q8_0 đáng gấp đôi bộ nhớ.

**KV q8_0 · thêm được bao nhiêu slot.** KV q8_0 tốn 17/32 byte mỗi giá trị = 53 % KV f16. Ở `-c 4096 × -np`: f16 `-np 8` = 4.608 MiB, `-np 16` = 9.216 MiB; q8_0 `-np 8` = 2.448 MiB, `-np 16` = 4.896 MiB. Cả bốn cấu hình khởi động được và server báo đúng số tính; f16 `-np 16` cộng 4,68 GiB trọng số thành 13,9 GB nên chạm swap, còn q8_0 `-np 16` chỉ 9,6 GB.

Sweep lại với `-ctk q8_0 -ctv q8_0` (cùng rate, cùng seed, cùng 20 request/mức):

| -np | KV f16 knee | KV q8_0 knee | p95 @0,25 (q8_0) | ITL p50 @0,25 (q8_0) |
|---|---|---|---|---|
| 1 | 0,10 | – | – | – |
| 2 | 0,10 | – | – | – |
| 4 | 0,10 | **0,25** | 0,54 s | 80 ms |
| 8 | 0,10 | **0,25** | 0,88 s | 85 ms |

KV q8_0 nâng knee 2,5 lần (0,10 → 0,25 req/s) và vẫn giữ ITL dưới SLO 100 ms. Cửa 1 gần như không đổi: KLD 0,012378 so với 0,012252 khi KV f16; same-top 91,42 % so với 91,57 %; base logits được tính lại bằng chính KV q8_0 để không trộn hai thay đổi, và Q8_0 tự so với mình ra KLD 0 tuyệt đối. Trên máy này KV q8_0 tốt hơn mặc định f16: cùng chất lượng, gấp đôi slot, knee 2,5 lần.

**-np 8 (KV f16).** Knee vẫn 0,10 req/s; từ 0,15 trở lên p95 nhảy lên 9,61 s và ITL 87 ms. Tám slot chỉ chia sức tính của một GPU cho nhiều request hơn, không xong thêm request nào mỗi giây.

**Prefix unique (không cache).** Mỗi request một tiền tố khác nhau: một request một mình TTFT 14,87 s; p95 42,77 s ở 0,02 req/s và 45,46 s ở 0,04 → knee dưới 0,02 req/s. Cùng máy, cùng prompt, chỉ bỏ khả năng tái dùng prefix: knee rơi từ 0,10 xuống dưới 0,02, tức prefix cache đáng ít nhất 5 lần throughput.

**Burstiness 0,5 (`-np 2`).** Tải dồn: p50 0,51 s nhưng p95 3,29 s ở 0,10 req/s (Poisson cùng mức: 0,80 s), goodput 0,089 req/s; knee dưới 0,10. Hàng chờ ngắn lúc bình thường không cứu được đuôi khi request đến thành cụm.

**$/1M token tại knee.** Giả định thuê máy 0,10 / 0,30 / 0,60 $/h; mỗi request 3.032 token prompt + 32 token output = 3.064 token:

| Cấu hình | knee req/s | token/s | $/1M @0,10 $/h | @0,30 $/h | @0,60 $/h |
|---|---|---|---|---|---|
| f16, -np 1/2/4 | 0,10 | 306 | 0,091 | 0,272 | 0,544 |
| q8_0 KV, -np 4 | 0,25 | 766 | 0,036 | 0,109 | 0,218 |

Số đầy đủ và log: `results/optional/` (`needle.json`, `slots.json`, `np8.json`, `np4-8-kvq8.json`, `prefix-unique.json`, `burst05.json`, `kld-q8kv.json`, `price.json`).

## Giới hạn

- **Base KLD là Q8_0, không phải BF16** (máy 16 GB không chứa nổi base 16 bit). KLD thật của Q4_K_M so với 16 bit sẽ cao hơn 0,0123, nên cửa 1 ở đây là cận dưới lạc quan; đừng dùng số này để so với báo cáo của nhóm đo với base BF16.
- Tập văn bản KLD nhỏ (8 chunk × 512 token, văn bản LogiX tự sinh) và chỉ 30 task tiếng Việt: đủ thấy lệch lớn, không đủ phân biệt chênh ±1 câu.
- Mỗi mức tải chỉ 20 request, p95 là giá trị thứ 19 nên răng cưa vài phần trăm giữa các mức là nhiễu, không phải xu hướng. Ladder bước 0,05 req/s, nên knee thật nằm trong khoảng 0,10–0,15; các `-np` hoà nhau ở độ phân giải này.
- Máy không quạt, nóng dần trong lúc đo: prefill Q4_K_M đo lúc nguội 220 t/s, có thể tụt thêm khi đo liên tục. Chỉ nên so các số trong cùng một lượt đo.
- Chỉ đo 2 bản quant (Q4_K_M, Q8_0); không đo BF16, không đo KV q8_0 trong sweep, không đo cửa 2 (needle 16k/32k), không đo `-np 8`. Model 8B Q4_K_M chiếm 4,68 GiB trên 16 GB RAM; nếu mở thêm app khác, số đo sẽ tệ hơn.
- Toàn bộ số trong báo cáo này lấy từ `results/*.json`; chạy lại trên máy khác (nhất là máy có GPU rời) sẽ ra knee khác, đó là mục đích của lab.
