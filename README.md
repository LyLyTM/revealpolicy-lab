# revealpolicy-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **trong masked diffusion language model, thứ tự
reveal token có phải là một phần của decoder không — và khi nào
confidence ordering, ngân sách bước, hay trộn policy thắng/thua
planning tối ưu?**

Lấy cảm hứng từ abstract của *Reveal Policies in Diffusion Language
Models* (Xingzi Xu, Karim Bouyarmane, arXiv:2612.37904, nộp
22/12/2026). Lab này chỉ đọc abstract, **không tái lập** thí nghiệm
của tác giả (khẳng định của tác giả: trộn reveal policies thắng
self-consistency 2,0 điểm trên LLaDA-1.5 và hoà Dream-7B ở GSM8K
held-out với bốn path; công thức vote exact dự đoán thứ hạng 70 tổ
hợp bốn path với rank correlation 0,94–0,96; exact planning thắng
confidence ordering 0,011–0,033 trên decoding graph MMLU nhỏ;
95,6–99,2% continuation randomized-order kết thúc ở lựa chọn dẫn đầu
MMLU). Mọi số dưới đây là của mô hình tự hình thức hoá trong repo này.

## Mô hình

- `n` vị trí token nhị phân. Bảng conditional cho, với mỗi trạng
  thái một phần (đã reveal một tập con) và mỗi vị trí còn mask,
  `P(x_i = 1 | trạng thái)`. Reveal policy nhân quả chọn vị trí tiếp
  theo dựa trên trạng thái hiện tại; token được lấy mẫu từ
  conditional (hoặc tempering `beta`, hoặc greedy).
- Conditional **tương thích** nếu tất cả cùng suy ra từ một phân phối
  chung; ngược lại là **không tương thích** — không tồn tại joint
  nào khớp mọi conditional.
- Ba họ bảng: `JointTable` (tương thích theo xây dựng), `PairTable`
  (n=2, conditional tường minh), `MeanFieldTable` (n=3: xác suất phụ
  thuộc cân bằng đã reveal `k = #1 − #0` qua đường đáp ứng `g[k]`,
  nghiêng theo odds bias từng vị trí; `g` tăng = herding/copying,
  `g` giảm = anti-copying, `g` phẳng = độc lập/tương thích).
- Policy: thứ tự cố định, confidence ordering (vị trí chắc nhất
  trước), random order (trộn đều mọi thứ tự), song song (reveal tất
  cả một lượt, độc lập), block reveal, và DP Bellman tối ưu thích
  ứng trên trạng thái. Ngân sách tính bằng **bước**: mỗi bước reveal
  một vị trí, hoặc dừng và điền song song phần còn lại.
- Utility chính: tổng có trọng số `(3,2,1)/6`; phụ: exact-match
  `(1,1,1)`. Census mean-field: mọi `g ∈ {1/4,1/2,3/4}^5` × bias
  `{1/2,2}^3` = 1.944 bảng. Census đối xứng dưới phép bù bit nên
  utility trung bình của mọi policy cố định đều đúng `0,5000` — nội
  dung nằm ở khoảng cách và tỉ lệ thắng/thua từng bảng.

## Phát hiện chính (exact, `benchmarks/run.py`, 10 bảng, ~25 giây)

- **Phụ thuộc policy ⟺ không tương thích, kiểm chứng toàn census
  n=2**: 729 bảng conditional trên lưới `{1/4,1/2,3/4}^6` chỉ có
  **11 bảng tương thích**, và đúng 718 bảng còn lại cho phân phối
  đáp án khác nhau giữa hai thứ tự reveal — **0 ca lệch cả hai
  chiều**. TV trung bình giữa hai thứ tự 0,3272, tối đa 0,5000.
  Với joint tương thích n=3, mọi policy (thứ tự, confidence, random
  order) khôi phục đúng joint; nhưng **tempering phá bất biến**:
  `beta=2` làm các thứ tự lệch nhau TV 0,0163 (và lệch joint
  0,3145), greedy lệch joint 0,5000, điền song song lệch 0,1875 mà
  vẫn giữ đúng mọi marginal và utility.
- **Confidence ordering thua random order ở gần nửa census**: trên
  1.944 bảng mean-field, đường kính policy (TV lớn nhất giữa các
  thứ tự) > 0 ở 1.920 bảng, trung bình 0,3253. Confidence dưới tối
  ưu Bellman ở 1.725/1.944 bảng (gap trung bình 0,0477, tối đa
  0,1882), dưới thứ tự cố định tốt nhất ở 1.577 bảng, và **dưới cả
  random order ở 932/1.944 (48,0%)**. Tính thích ứng (Bellman so
  thứ tự cố định tốt nhất) chỉ thắng ở 744 bảng, gain trung bình
  0,0044 — phần lớn giá trị nằm ở việc chọn đúng thứ tự, không phải
  thích ứng theo token đã reveal.
- **Dừng sớm + điền song song thắng planning tuần tự đầy đủ**: DP
  có thêm hành động "dừng, điền song song phần còn lại" đạt utility
  trung bình 0,5973 so Bellman tuần tự bắt buộc reveal hết 0,5477,
  thắng nghiêm ngặt ở 1.737/1.944 bảng; ngay cả **điền song song
  một bước cũng thắng Bellman tuần tự ở 822 bảng**. Ngân sách 2
  bước tối ưu đã đạt 0,5838 — hơn toàn bộ planning tuần tự không
  giới hạn bước. Trong mô hình này, reveal thêm dưới conditional
  không tương thích thường kéo đáp án đi xa hơn là giúp.
- **Ngân sách kỳ vọng: ngẫu nhiên hoá có giá trị thật**: với ngân
  sách kỳ vọng 2 bước, trộn hai chiến lược (ví dụ song song 1 bước
  với tuần tự 3 bước) thắng mọi chiến lược tất định ≤2 bước ở
  202/1.944 bảng, gain tối đa 0,0863. Dưới ngân sách cứng thì tối
  ưu luôn ở một policy tất định (đỉnh polytope); ràng buộc kỳ vọng
  là nơi mixture thắng.
- **Trộn policy thắng self-consistency chỉ khi đáp án có ≥3 lựa
  chọn**: đáp án hai giá trị thì độ chính xác plurality đơn điệu
  theo xác suất đáp án đúng của từng path nên ensemble tốt nhất
  luôn là lặp lại path tốt nhất (kiểm chứng bằng test trên mọi 70
  tổ hợp). Đáp án là cặp token đầu (4 lựa chọn), 4 path, tập con
  108 bảng: mix tốt nhất trong 70 tổ hợp đạt 0,6387 so
  self-consistency tốt nhất 0,6343, thắng ở 45/108 bảng; mix 4 thứ
  tự không tune 0,4928 vẫn thắng self-consistency theo confidence
  0,4037 ở 72/108 bảng — nhưng cả hai đều dưới path đơn tốt nhất
  0,5155 khi chưa tune tổ hợp.
- **Marginal ban đầu không quyết định được quyết định reveal đầu
  tiên**: 1.944 bảng chỉ có 24 vector marginal ban đầu phân biệt;
  trong cùng một vector marginal, utility tối ưu trải rộng trung
  bình 0,2186 (tối đa 0,3130) và vị trí reveal đầu tối ưu không duy
  nhất ở 21/24 nhóm. Thông tin đáp ứng (conditional sau reveal)
  mang phần lớn giá trị quyết định, đúng tinh thần kết quả
  value-of-information của bài gốc.
- **Polytope luật tới được rất nhỏ**: ví dụ herding có 192 policy
  nhân quả tất định nhưng chỉ **12 luật cuối phân biệt**, utility
  trong [0,4867, 0,6127], Bellman chạm đỉnh trên; random order nằm
  trong khoảng. Greedy token khoá cứng herding: từ một token 1 đã
  reveal, mọi continuation greedy random-order đều kết thúc
  `(1,1,1)` với xác suất 1 (và `(0,0,0)` từ token 0) — lựa chọn
  dẫn đầu tự củng cố hoàn toàn trong mô hình này.
- **Họ conditional quyết định độ khó**: herding và anti-copying đều
  làm confidence thua tối ưu ở ~80% bảng của họ (115/144 và 112/144,
  gap 0,0226 và 0,0329); họ phẳng (tương thích) gap đúng 0. Ở n=4–5
  mẫu herding/anti, khoảng cách confidence–Bellman và lợi ích dừng
  sớm vẫn giữ nguyên chiều.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test
python3 benchmarks/run.py               # 10 bảng exact, ~25 giây
```

## Giới hạn

Token nhị phân, `n ≤ 5`, conditional mean-field một chiều — mô hình
đồ chơi để tách cơ chế (tương thích, ngân sách, trộn policy), không
phải mô hình của một DLM thật. Utility trọng số và census đối xứng
là lựa chọn của lab; các tỉ lệ thắng/thua là tính chất của census
này. Chưa đọc toàn văn bài gốc: định nghĩa polytope/Bellman/occupancy
của tác giả có thể khác chi tiết (ví dụ chi phí mỗi bước, cách tính
ngân sách kỳ vọng).

## English summary

Exact rational model of reveal policies in masked diffusion LMs,
inspired by the abstract of arXiv:2612.37904 (not a reproduction).
Over a 729-table census at n=2, policy dependence holds exactly iff
the conditionals are incompatible (11 compatible, 718 dependent, no
mismatches). Over 1,944 mean-field tables at n=3, confidence ordering
loses to random ordering on 48% of tables and trails Bellman-optimal
planning by 0.0477 on average; adding a stop-and-parallel-fill action
beats full sequential planning on 1,737/1,944 tables, and even a
2-step budget beats unlimited sequential planning on average.
Randomised mixtures beat every deterministic strategy under an
expected (not hard) step budget on 202 tables. Policy mixing beats
self-consistency only with ≥3 answer options (45/108 tables, 4 paths,
all 70 compositions). Initial marginals do not determine the optimal
first reveal (21/24 marginal groups).

MIT License.
