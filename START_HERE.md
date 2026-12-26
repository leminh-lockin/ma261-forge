# Bắt đầu ở đây

## Bật, tắt và xoá dữ liệu

Mở terminal rồi chạy:

| Việc | Lệnh |
|---|---|
| Bật app | `~/MA261-FORGE/start.sh` |
| Tắt app | `~/MA261-FORGE/stop.sh` |
| Xoá hết tiến độ, làm lại từ đầu | `~/MA261-FORGE/reset.sh` rồi gõ `yes` |

App mở tại http://127.0.0.1:8261. Đóng tab trình duyệt không tắt app, và mở lại địa chỉ đó là học tiếp. Sau khi khởi động lại máy, bạn cần chạy lệnh bật một lần nữa.

Tiến độ được lưu tự động và có bản sao mỗi ngày trong `data/learner/backups/`. Lệnh xoá cũng giữ một bản sao ở đó, tên bắt đầu bằng `before-reset`.

## Việc cần làm ngoài app

Purdue chỉ cho thi credit exam MA 26100 **một lần**.

1. **Email academic advisor ngay.** Bạn cần form cho phép thi, và trang của khoa Toán yêu cầu đã có credit MA 16600.
2. **Đăng ký trước 23:45 ngày 14/1/2027.** Đăng ký mở từ 7/12/2026.
3. **Chọn buổi thi** ở LILY 1105: 16/1 lúc 10:00 hoặc 13:30, hoặc 19/1 lúc 18:30.

Đề có 20 câu, không dùng máy tính, cần 85% để đạt, tức là đúng ít nhất 17 câu. Hãy kiểm tra lại trên [trang của khoa Toán](https://www.math.purdue.edu/academic/undergrad/credit/index.html) trước khi đăng ký.

## Ngày đầu tiên

1. Bấm **START TODAY'S TRAINING** và làm bài chẩn đoán 24 câu, khoảng 50 phút. Không biết thì chọn "I don't know" thay vì đoán, vì kế hoạch dựa trên câu trả lời của bạn.
2. Ở ô bên phải, bấm **Change date, pace or hours** để chọn buổi thi, số giờ học mỗi ngày và kế hoạch 7, 14 hoặc 21 ngày.
3. Mỗi ngày chỉ cần bấm lại nút đó. App chọn việc tiếp theo: ôn lỗi cũ, bài mới, sửa phần yếu, rồi luyện trộn.

## Năm mục

| Mục | Dùng để |
|---|---|
| Today | Việc hôm nay |
| Learn | 37 bài học, đoạn video, trang sách, hình tương tác, tìm trong lời giảng |
| Practice | Luyện trộn, câu lạ, câu thi Purdue cũ, bài tập Briggs, sổ lỗi sai |
| Exams | Đề thi thử có giờ, đề cũ, final giữ riêng |
| Progress | Bằng chứng bạn đã sẵn sàng tới đâu |

Phím tắt khi làm bài: `A` đến `E` để chọn, `Enter` để nộp và sang câu.

## Bài tập sách Briggs

Mở một bài học rồi bấm **Briggs exercises**. Làm ra giấy, bấm **Show the solution** để so với lời giải của sách, rồi tự chấm Right, Partly right hoặc Wrong. Bài chưa đúng nằm trong sổ lỗi sai để làm lại từ hôm sau. Vì bạn tự chấm nên các bài này chỉ ảnh hưởng ít tới mức thành thạo.

Mặc định app chỉ hiện các bài sát dạng thi. Bấm **Show all** để xem mọi bài của mục đó.

## Chỉ xem thử, không tính

- **Đang mở đề thi:** bấm **Skip, just looking**. Câu trả lời bị xoá và tiến độ không đổi.
- **Đã nộp bài:** bấm **I was only looking, remove this result** ở trang kết quả.
- **Đang luyện tập:** bấm **Leave without counting**.
- **Mở đề rồi bỏ đó:** nếu bạn chưa trả lời câu nào, app tự bỏ bài khi hết giờ.

Đề final giữ riêng thì khác: đã mở ra là bạn đã thấy câu hỏi, nên lần sau nó chỉ tính như đề thường. App sẽ hỏi lại trước khi mở.

## Dùng đề final giữ riêng

Vài đề final gần đây không bao giờ xuất hiện trong luyện tập. Chỉ lần làm đầu tiên mới đo đúng sức bạn, nên hãy để dành cho tuần cuối.

## Mức sẵn sàng

App không hứa chắc bạn sẽ đậu. Mức cao nhất cần đủ mọi kỹ năng chính thức, nhớ được sau nhiều ngày, làm tốt câu lạ và ba đề thi thử liên tiếp từ 95%.

## Khi có trục trặc

- Trang không mở: chạy `./stop.sh` rồi `./start.sh`.
- Video không chạy: kiểm tra thư mục `~/Downloads/Chenflix_MA261` còn đó.
- Phần còn thiếu nằm trong [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) và [PROJECT_STATUS.md](PROJECT_STATUS.md).
