# Thống kê ứng viên HGERE chưa lọc chồng lấn

Nguồn: pruner seed 46, các tệp `ent_pred_*_overlap.json`. Chỉ thống kê biên và cặp ứng viên; loại thực thể đính kèm trong tệp không được dùng để tính các độ phủ dưới đây.

| Tập | Span | Cặp có thứ tự | Biên gold giữ lại | Quan hệ đủ hai biên |
|---|---:|---:|---:|---:|
| train | 31821 | 516516 | 5597/5598 | 3214/3215 |
| dev | 4806 | 79448 | 807/811 | 450/455 |
| test | 9474 | 154568 | 1666/1685 | 955/974 |

Các số liệu này chưa phải kết quả NER/RE cuối của pha joint. Dự đoán joint đang lưu có cấu hình đầu vào `ent_pred_test.json`; chưa có bộ dự đoán được xác nhận chạy từ tệp chưa lọc. Thư mục output HGERE hiện không chứa trọng số để thực hiện suy luận lại. Vì vậy, chưa thay các F1, thời gian, dự đoán đúng/sai và các ví dụ qua 5 run trong báo cáo bằng số liệu giả định của đầu vào mới.

Nếu khôi phục được đúng checkpoint joint, có thể đánh giá lại với ứng viên chưa lọc và scorer chung. Việc chọn checkpoint trên dev cũng cần ghi rõ đang giữ checkpoint cũ hay chọn lại bằng dev chưa lọc; hai điều kiện đó khác nhau. Không huấn luyện hoặc suy luận backbone trong lần tính thống kê này.
