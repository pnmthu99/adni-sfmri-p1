# CLAUDE.md

Dự án: ADNI (CN/MCI/AD), MIND + FC/ALFF → normative model và Graph Transformer chẩn đoán/tiên lượng.
Người dùng viết tiếng Việt, trả lời bằng tiếng Việt.

## Đọc trước khi làm gì
- **`PROJECT_SUMMARY.md`**: mục tiêu, quyết định đã chốt (mục 3), trạng thái, sự cố, "Việc tiếp theo". Quyết định đã chốt thì không bàn lại trừ khi người dùng hỏi.
- `config/paths.sh`: mọi đường dẫn, Docker image, giới hạn tài nguyên. Script nào cũng `source` file này.
- Model (Aim 1–2): `source config/model_env.sh && $MODEL_PY 03_models/...` (conda riêng, không cài vào Python hệ thống). Dataset: `02_features/05_build_dataset.py`.
- Dữ liệu và output ở `$WORK=/home/thupnm/thupnm-wp/adni_work` (ngoài repo): `bids/`, `freesurfer/`, `derivatives/`, `work/`, `logs/`, `qc/`, `selection/`, `tables/`.

## Quy tắc bắt buộc
- **Dữ liệu ADNI: chỉ đọc metadata** (tên file, JSON, bảng), không đọc nội dung ảnh. `/shared-data/adni_sfmri` chỉ đọc.
- **Version cố định đến hết dự án**: `nipreps/mriqc:24.0.2`, `nipreps/fmriprep:25.2.7`, `pennlinc/xcp_d:26.3.0`. Đổi tham số XCP-D làm đổi `ConfigurationHash` (xem summary).
- Máy dùng chung: tối đa `MAX_CPUS=26`, `MAX_MEM_GB=100`. Không có Slurm/Apptainer, chỉ Docker, luôn chạy `-u $(id -u):$(id -g)`.
- **Việc dài chạy trong tmux phiên `adni`**, mỗi việc một cửa sổ (`tmux new-window -d -t adni -n <tên> "...; exec bash"`). Đóng cửa sổ luôn ghi rõ tên: `tmux kill-window -t adni:=<tên>`; `kill-window` không có `-t` đóng cửa sổ đang active (2026-12-03 đã lỡ đóng `xcpd2`, XCP-D dừng 2 ngày). Không chặn chờ job dài: trả lời trước, kiểm tra ở lượt sau.
- Script phải chạy lại được: trạng thái từng subject là file `logs/<bước>/<sub>.done|.failed|.excluded`; có `.done` thì bỏ qua.
- **Lưu trữ**: không giữ BOLD thể tích MNI; `05_xcpd.sh` tự xóa sau khi XCP-D xong (`XCPD_KEEP_VOLUME=1` để giữ). Xóa/ghi đè dữ liệu khác phải hỏi người dùng trước.
- Ghi quyết định và sự cố mới vào `PROJECT_SUMMARY.md` (có ngày), commit + push lên `main`.

## Check tiến độ
```bash
bash status.sh                         # fMRIPrep / XCP-D / máy
python3 01_preprocess/05c_xcpd_qc.py   # QC motion theo nhóm → $WORK/qc/xcpd_qc.tsv
tmux list-windows -t adni
```
Lỗi mới: `grep LỖI $WORK/logs/fmriprep/_progress.log`, rồi đọc `logs/fmriprep/<sub>.log` và `freesurfer/<sub>/scripts/recon-all*.log`.
Báo cáo: số xong/509, lỗi mới và nguyên nhân, QC theo nhóm (AD/MCI), ước tính ngày xong (theo tốc độ 24 giờ gần nhất).

## Hàng đợi đang chạy (đợt AD + MCI, 509 subject)
- `adni:fmriprep2`: `04_fmriprep.sh --list $WORK/selection/subjects_fmriprep.txt`, 10 job × 4 core. Đổi số job khi đang chạy: `pkill -USR1|-USR2 -u $(id -u) -x xargs`.
- `adni:xcpd2`: `05_xcpd.sh --follow`, tự nhận subject vừa xong fMRIPrep.
- `adni:fmriprep_cn`: `04b_fill_queue.sh` (log `logs/fmriprep/_fill_queue.log`): khi hàng đợi AD/MCI hết subject chờ, lấp từng slot trống bằng CN (`selection/subjects_fmriprep_new.txt`, 636), tổng container fMRIPrep ≤ số trong `logs/fmriprep/_max_jobs` (9; đổi số job = ghi số mới vào file). Tự mở lại XCP-D `--follow` ở `adni:xcpd3` nếu vòng cũ đã dừng. Hàng AD/MCI (xargs) đổi số job bằng `kill -USR1|-USR2 <pid>` (`pgrep -af xargs`).
- `adni:features`: `02_features/02_mind.sh --follow` (MIND_JOBS=2, mỗi job 1 core): 30 phút/lần chạy `01_fc_alff.py` (gom FC/ALFF/ReHo từ XCP-D) và tính MIND cho subject mới xong fMRIPrep; log `logs/mind/`. Output `$WORK/features/`.
- Lưu ý: `--follow` nhớ subject đã chạy trong bộ nhớ. Chạy lại fMRIPrep cho subject đã có XCP-D thì phải tự chạy `bash 01_preprocess/05_xcpd.sh <sub>`.
- Chạy lại subject lỗi: `04_fmriprep.sh --retry-failed` (hoặc `--list file`). FreeSurfer hỏng (file 0 byte) thì phải chạy lại từ đầu, không resume.
