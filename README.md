# omwu-lab

Mô phỏng bài báo **"Dimension-Dependent Best-Iterate Convergence of
Optimistic Multiplicative Weights"** (Zhen Zou, arXiv:2612.26146v2,
nộp 16/12/2026, sửa 17/12/2026): với game zero-sum ma trận, best iterate
của OMWU (Optimistic Multiplicative Weights Update) từ khởi tạo đều có
số mũ hội tụ phụ thuộc chiều một cách sắc nét — `p_2 = 1/2` ở game
2×2, nhưng ngay ở 3×3 đã có cận dưới `Ω((T log T)^-1/3)` bác bỏ phỏng
đoán `Õ(T^-1/2)`, trong khi mọi game 3×3 vẫn đạt `O(T^-1/28)`; ở
`d×d`, mỗi khối relay bảy hành động làm số mũ cận dưới giảm một nửa,
`2^-O(d^2 log d) ≤ p_d ≤ 2^-Ω(d)`, và random iterate là `Θ_d(1)`
(không hội tụ) trong khi average iterate là `O(1/T)`.

> English summary: a toy-scale simulation of dimension-dependent
> best-iterate convergence of OMWU. Exact duality-gap oracle, the
> paper's explicit 3x3 log-pit witness (Eq. 8) run in log-probability
> space, MWU / Euclidean OGDA / reflected gradient / epoch-restart
> baselines, support-enumeration equilibrium oracle, adversary search
> over matrices, and the seven-action relay exponent table. The
> paper's Figure 1/2 numbers at L = 5 are replicated exactly.

## Cài đặt những gì

- **Động lực học**: OMWU đúng Eq. (2) của bài báo (trạng thái giữ ở
  không gian log-xác suất nên hố log sâu −470 không underflow), MWU
  thường, OGDA Euclid, reflected gradient một phép chiếu (đúng dạng
  Hình 2 của bài báo), OMWU restart theo epoch về trung bình epoch
  trước. Mỗi lần chạy ghi best / last / mean (random iterate) /
  average-iterate duality gap `G(p,q) = max_j (Aᵀp)_j − min_i (Aq)_i`.
- **Chứng nhân 3×3**: ma trận tường minh Eq. (8) với `ε = e^-L`,
  `δ = 10Lε²`, cân bằng hỗn hợp đầy đủ duy nhất, các mốc chứng minh
  `t0 < tM < t1 < T_L`, chẩn đoán hố log `s_t = log(x_{t,3}/x_{t,2})`,
  năng lượng KL nhị phân `H_t`, thời điểm `y_{t,3}` cắt `ε`.
- **Oracle cân bằng chính xác**: liệt kê support + giải hệ thờ ơ
  (Gaussian elimination tự cài), kiểm chứng tính duy nhất/hỗn hợp đầy
  đủ của chứng nhân và các game biên/suy biến.
- **Tìm kiếm đối kháng**: ma trận ngẫu nhiên + leo đồi nhiễu Gauss tối
  đa hoá best-iterate gap tại horizon cố định theo chiều `d = 2,3,4`.
- **Họ game**: lõi 2×2 (chỉ giữ hạng tử `ε(x₁−a)(y₁−a)`), game cyclic
  phản đối xứng, game ngẫu nhiên, game biên (hành động bị trội, trùng
  hành động, cân bằng thuần, ma trận 0/hằng).

## Phát hiện chính (benchmark 15 bảng, ~172 giây)

- **Tái lập Hình 1/2 của bài báo gần như tuyệt đối** ở `L = 5`,
  `η = 0,003`, `T = 2·10⁶`: best gap `2,174·10^-4` tại đúng
  `t = 869.141` (bài báo: `2,17·10^-4` tại 869.141, gấp 6,45 lần sàn
  `ε/200`), hố log `s_min = −469,8` (bài báo ≈ −470), `y₃` cắt `ε`
  tại `t = 869.142`, `H_t` min toàn cục `0,299` (bài báo: luôn trên
  0,299; sàn chứng minh 0,14, đo trên cửa sổ được 0,440),
  `min |X|+|Y| = 0,0995` (chứng minh > 0,05). Reflected gradient cùng
  `η` cho best gap `6,82·10^-5`, thấp hơn OMWU đúng 3,19× (bài báo
  3,2×) — khoảng cách entropic/Euclid thấy rõ ngay ở quy mô đồ chơi.
- **Sàn `ε/200` giữ vững ngoài vùng tiệm cận**: quét stress đúng giao
  thức Hình 2b (`T = 0,2/(ηεδ)`, gấp 400 lần `T_L` chưa làm tròn) cho
  best gap gấp 46,0 / 20,9 / 13,5 / 10,4 lần `ε/200` tại
  `L = 3 / 3,5 / 4 / 4,5` (bài báo: 20,9× tại L = 3,5 giảm dần về
  2,5× tại L = 5,5). Độ dốc log-log best-vs-T đo được −0,72, dốc hơn
  −1/3 vì hằng số tỉ lệ đang co về sàn khi L tăng; số mũ −1/3 là
  khẳng định tiệm cận `L ≥ 12`, nơi `T_L ≈ 6·10^12` — ngoài tầm mô
  phỏng trực tiếp, và đó chính là nội dung của định lý.
- **Hành động thứ ba là cái bẫy, lõi 2×2 thì không**: cùng `ε`, lõi
  2×2 đạt best gap `1,83·10^-4` tại `T = 10⁶` (L = 4) trong khi
  chứng nhân 3×3 kẹt ở `1,236·10^-3` — best iterate đóng băng sau
  thời điểm bàn giao, mean gap của chứng nhân cao gấp 3–5 lần lõi
  2×2 ở mọi checkpoint. Cơ chế đúng như bài báo mô tả: hành động 3
  rơi vào hố log, hai hành động đầu dao động với năng lượng KL bị
  chặn xa 0 trong lúc `y₃` bò xuống cắt `ε`.
- **Tính lạc quan gần như không quan trọng trên chứng nhân, restart
  cứu mean chứ không cứu best**: MWU thường cho best gap trùng OMWU
  tới 4 chữ số (t_best lệch 27 bước trên 271.257) vì gradient hiệu
  dụng có thang `ε`. Restart mỗi 10⁵ bước kéo mean gap
  `3,91·10^-3 → 1,10·10^-3` nhưng best chỉ nhích
  `2,174·10^-4 → 2,087·10^-4` và average-iterate gap còn tệ đi.
  OGDA và reflected gradient trùng nhau từng bước trên game song
  tuyến tính (`F(2x−x_prev) = 2F(x)−F(x_prev)`) — hai baseline Euclid
  của bài báo là một ở đây.
- **Bước `η` chỉ đổi thang thời gian trong vùng chứng minh**: best
  gap bất biến `1,236·10^-3` với `η = 0,003 / 0,01 / 0,03` và
  `t_best` tỉ lệ nghịch đúng `1/η` (121.576 / 36.463 / 12.145); `η`
  lớn hơn (0,1–0,5) thoát hố sớm hơn một phần nhưng mean gap phình
  2–3 lần, trong khi average-iterate gap cải thiện đều theo `η`.
  Khởi tạo gần cân bằng cho best tốt hơn 7 lần khởi tạo đều; khởi tạo
  nặng hành động 3 tệ hơn 4 lần — tính đồng đều theo instance là chỗ
  khó, không phải một quỹ đạo cụ thể.
- **Đối kháng leo đồi thấy `p_2 = 1/2` nhưng mù họ log-pit**: tìm kiếm
  ma trận tối đa hoá best gap tại `η = 0,05` cho độ dốc −0,49 ở
  `d = 2` (đúng mốc 1/2), nhưng −0,64 / −0,56 ở `d = 3 / 4` — leo đồi
  không tự tìm ra cấu trúc `ε, δ ~ ε²` của chứng nhân, chỉ thấy độ
  lớn worst-case tăng theo chiều (0,145 / 0,198 / 0,291 tại
  `T = 1000`). Game cyclic hiền lành cũng lộ hiệu ứng chiều: best
  gap tại `T = 20.000` đi từ `10^-4` (d = 3) lên `0,097` (d = 8)
  với cùng nhiễu khởi tạo; game ngẫu nhiên mean gap tăng theo d
  trong khi average-iterate gap giữ ~`10^-3`.
- **Quy tắc chọn iterate tách nhau đúng bảng của bài báo**: trên
  chứng nhân L = 5, average-iterate gap dốc −0,82 (hướng `O(1/T)`),
  best dốc −0,51 trên cửa sổ đồ chơi, còn mean (random iterate) và
  last gap đứng ở thang `10^-3`–`10^-2` không chịu xuống — dạng
  hữu hạn của `Θ_d(1)`. Game biên/suy biến (Định lý 4 cho phép cả
  hai) hội tụ best iterate nhanh hơn hẳn chứng nhân nội bộ: hành
  động trùng cho best `2·10^-6`, hành động bị trội `4,7·10^-3` tại
  `T = 20.000` — cực trị nằm ở cân bằng hỗn hợp đầy đủ gần biên,
  không nằm ở biên.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test
python3 benchmarks/bench_omwu.py        # 15 bảng, ~3 phút
```

Thuần thư viện chuẩn Python ≥ 3.10, không phụ thuộc ngoài.

## Giới hạn

- Vùng định lý `L ≥ 12` có `T_L` tới `10^12`–`10^13` bước, không mô
  phỏng trực tiếp được; mọi số đo ở đây là `L ≤ 5` (đúng vùng hình
  minh hoạ của bài báo) nên độ dốc đo được là hiện tượng hữu hạn,
  không phải kiểm chứng số mũ tiệm cận.
- Khối relay bảy hành động của Định lý 2 chỉ được lập bảng số mũ,
  chưa dựng ma trận relay tường minh; tìm kiếm đối kháng là cận dưới
  cho worst-case, không phải worst-case thật.
- Số liệu của bài báo trích dẫn để đối chiếu; phần tái lập là của
  repo này.

## Nguồn

- Zhen Zou, "Dimension-Dependent Best-Iterate Convergence of
  Optimistic Multiplicative Weights", arXiv:2612.26146v2 [cs.GT],
  https://arxiv.org/abs/2612.26146v2
