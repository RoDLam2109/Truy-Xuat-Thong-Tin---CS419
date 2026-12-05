# Evaluating the Robustness of Information Retrieval Models under Noisy Vietnamese Queries

Đồ án CS419: đo mức suy giảm chất lượng truy xuất văn bản pháp luật khi câu truy vấn tiếng Việt bị gõ sai, viết tắt, bỏ dấu hoặc lỗi hỗn hợp.

Repo đang được sắp xếp lại:

| Đường dẫn | Nội dung |
|---|---|
| [data/](data/README.md) | Dữ liệu Zalo Legal và bộ nhiễu hiện tại **NoiseV2** |
| `src/` | Code hiện tại: `00_prepare_data.py` tạo dữ liệu, `00_make_noise.py` sinh NoiseV2 |
| [old/](old/README.md) | Toàn bộ code, cấu hình, tài liệu và kết quả trước đây, giữ nguyên nội dung |

Các điểm số trong `old/` được đo trên bộ nhiễu cũ, không phải NoiseV2.

## Chạy lại code cũ

Chạy từ thư mục `old/`; các lệnh trong tài liệu cũ tính đường dẫn từ đây.

```bash
uv sync --locked
cd old
uv run python -X utf8 -m unittest discover -s tests -q
```

- Code cũ tìm dữ liệu ở `old/data/zalo_legal/`. Thêm `--data-dir ../data/zalo_legal` để dùng dữ liệu chung (`prepare_terms.py` dùng `--input-dir`, `generate_noise.py` dùng `--input` trỏ tới file query).
- Nếu máy đã có thư mục `outputs/` từ trước, chuyển nó thành `old/outputs/`.
- Với lệnh PowerShell cũ, thay `.\.venv\` bằng `..\.venv\`.
