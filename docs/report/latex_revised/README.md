# Mã nguồn báo cáo NLP đã biên tập

Tệp đầu vào là `main.tex`. Các tệp nội dung được chia theo bảy phần của báo cáo; `cover.tex` chứa bìa và danh sách thành viên. Logo cùng ba hình được đóng gói trong thư mục này.

## Biên dịch

Sử dụng Tectonic hoặc XeLaTeX với các phông **Times New Roman**, **Arial** và **Cambria Math** đã cài trên máy. Chạy lệnh từ chính thư mục chứa `main.tex`:

```powershell
tectonic --keep-logs main.tex
```

Hoặc chạy XeLaTeX hai lần để cập nhật mục lục và các tham chiếu:

```powershell
xelatex main.tex
xelatex main.tex
```

Kết quả là `main.pdf`. Không dùng pdfLaTeX vì nguồn sử dụng Unicode và `fontspec`. Trên dịch vụ biên dịch không có ba phông trên, cần cung cấp phông hợp lệ hoặc thay các lệnh `setmainfont`, `setsansfont`, `setmathfont` bằng phông tương ứng có hỗ trợ tiếng Việt.

## Cấu trúc

- `main.tex`: lớp `cas-sc`, kiểu chữ, khổ giấy, mục lục và thứ tự nội dung.
- `cover.tex`: bìa theo mẫu và logo đã cung cấp.
- `overview.tex`, `data.tex`, `methods.tex`: giới thiệu, dữ liệu và phương pháp.
- `experiments.tex`, `comparison.tex`, `errors.tex`: tái lập, so sánh và phân tích lỗi.
- `conclusion.tex`, `references.tex`: demo, kết luận và tài liệu tham khảo.
- `figures/`: hình chú giải SciERC và các biểu đồ được giữ lại từ báo cáo gốc.
- `cas-sc.cls`, `cas-common.sty`: các tệp lớp Elsevier đi kèm bản nguồn ban đầu; giữ thông tin bản quyền trong tệp.

Ghi chú biên tập lịch sử được lưu ngoài repository, không thuộc nội dung báo cáo. Gói nguồn không bao gồm dữ liệu SciERC, mô hình hoặc kết quả chạy.
