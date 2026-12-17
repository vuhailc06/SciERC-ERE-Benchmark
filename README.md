# Nhận diện thực thể và trích xuất quan hệ trên SciERC

Mã nguồn tái lập PURE, PL-Marker, HGERE và baseline MaxEnt + SVM, kèm phân tích dự đoán qua 5 run.

- [Báo cáo PDF hiện hành](docs/report/report.pdf)
- [Nguồn LaTeX và cách biên dịch](docs/report/latex_revised/README.md)

| Thư mục | Nội dung |
|---|---|
| dataset/scierc | Train/dev/test dùng trong thực nghiệm |
| methods | Mã gốc, bản cập nhật và baseline nhóm cài đặt |
| notebooks | Notebook chạy trên Kaggle |
| outputs | Dự đoán, cấu hình, nhật ký và trọng số cục bộ |
| scripts | Chấm điểm, EDA, phân tích lỗi và tài nguyên |
| analysis | Bảng số liệu, biểu đồ, ví dụ và kiểm tra tính nhất quán |
| docs/report | Báo cáo cuối và nguồn LaTeX |
| demo | Bản khám phá dự đoán lưu sẵn bằng HTML/JavaScript |
| papers | Tài liệu nghiên cứu tham khảo |

## Chạy phân tích

Từ thư mục này:

```powershell
python scripts/audit_and_score.py
python scripts/quantitative.py
python scripts/error_analysis.py
python scripts/quantitative_uncertainty.py
python scripts/quantitative_figures.py
```

Scorer chung chuẩn hóa mỗi quan hệ đối xứng thành một sự kiện. Các script phân tích dự đoán đã lưu, không yêu cầu chạy lại backbone. Một số script cần NumPy và Matplotlib; kiểm đếm tham số cần thêm PyTorch. Điều kiện đầu vào và cách tổng hợp run được mô tả trong báo cáo.

Mở `demo/index.html` để xem demo hiện có. Báo cáo trình bày demo đã hoàn thành bằng Streamlit; thư mục `demo` hiện lưu bản khám phá bằng HTML/JavaScript.

## Trọng số và nguồn mã

Trọng số lớn được giữ trên máy nhưng loại khỏi Git bằng `.gitignore`. Bản clone mới không chứa đầy đủ checkpoint; cần bổ sung trọng số tương ứng trước khi suy luận hoặc tiếp tục huấn luyện. Cấu hình, nhật ký và dự đoán được giữ để phân tích.

README và thông tin bản quyền mã tác giả được giữ trong từng thư mục. [UPSTREAM_PROVENANCE.json](methods/UPSTREAM_PROVENANCE.json) ghi nguồn và commit các checkout đã có trên máy. Bản cập nhật nằm tại các thư mục `*-reproduce`.
