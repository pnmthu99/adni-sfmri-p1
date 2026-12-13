#!/usr/bin/env bash
# Xem nhanh tiến độ toàn dự án, không cần vào tmux.
# Cách dùng:  bash status.sh   (chạy trong thư mục repo)
source "$(dirname "$(readlink -f "$0")")/config/paths.sh"

echo "===== $(date '+%F %T') ====="
echo "--- tmux (phiên adni) ---"
if tmux has-session -t adni 2>/dev/null; then
    tmux list-windows -t adni -F '  cửa sổ #{window_index}: #{window_name}  (lệnh đang chạy: #{pane_current_command})'
else
    echo "  Không có phiên adni"
fi

echo "--- Giải nén ---"
for d in "$RAW_DIR"/*_bids*/; do
    g=$(basename "$d")
    if [[ -f $d/.extract_done ]]; then echo "  $g: xong ($(cat "$d/.extract_done"))"
    else                               echo "  $g: ĐANG chạy hoặc dừng giữa chừng, đã có $(du -sh "$d" | cut -f1)"; fi
done

echo "--- BIDS gộp ---"
if [[ -f $TABLES_DIR/group_labels.tsv ]]; then
    tail -n +2 "$TABLES_DIR/group_labels.tsv" | cut -f2 | sort | uniq -c | sed 's/^/  /'
fi
echo "  tổng: $(ls -d "$BIDS_DIR"/sub-* 2>/dev/null | wc -l) subject (đã chọn cho fMRIPrep: $(cat "$WORK"/selection/subjects_fmriprep{,_new}.txt 2>/dev/null | grep . | sort -u | wc -l))"

NB=$(ls -d "$BIDS_DIR"/sub-* 2>/dev/null | wc -l)
# subject đã chọn ở 03b: đợt AD/MCI (subjects_fmriprep.txt, 509) + đợt mới (subjects_fmriprep_new.txt, CN 636)
NS=$(cat "$WORK"/selection/subjects_fmriprep.txt "$WORK"/selection/subjects_fmriprep_new.txt 2>/dev/null | grep . | sort -u | wc -l)
(( NS > 0 )) || NS=$NB
for step in mriqc fmriprep xcp_d; do
    L=$LOG_DIR/$step
    [[ -d $L ]] || continue
    case $step in
        mriqc) tot=$NB; cname=mriqc_ ;;        # MRIQC chạy trên toàn bộ BIDS
        fmriprep) tot=$NS; cname=fmriprep_ ;;  # fMRIPrep/XCP-D chỉ chạy subject đã chọn
        xcp_d) tot=$NS; cname=xcpd_ ;;
    esac
    ex=$(ls "$L"/*.excluded 2>/dev/null | wc -l)
    echo "--- $step ---"
    echo "  xong: $(ls "$L"/*.done 2>/dev/null | wc -l) / $tot   lỗi: $(ls "$L"/*.failed 2>/dev/null | wc -l)$( ((ex)) && echo "   loại (<60 s sạch): $ex")   đang chạy: $(docker ps --format '{{.Names}}' 2>/dev/null | grep -c "^$cname")"
    [[ -f $L/_progress.log ]] && tail -3 "$L/_progress.log" | sed 's/^/  /'
    if [[ $step == xcp_d ]] && ! pgrep -u "$(id -u)" -f "05_xcpd.sh --follow" >/dev/null; then
        nf=$(ls "$LOG_DIR"/fmriprep/*.done 2>/dev/null | wc -l)
        nx=$(ls "$L"/*.{done,excluded} 2>/dev/null | wc -l)
        (( nf > nx )) && echo "  !! CẢNH BÁO: vòng XCP-D --follow KHÔNG chạy, $((nf - nx)) subject xong fMRIPrep đang chờ XCP-D"
    fi
done

echo "--- features (02_features) ---"
FD=$WORK/features; L=$LOG_DIR/mind
nf=$(ls "$LOG_DIR"/fmriprep/*.done 2>/dev/null | wc -l)
nx=$(ls "$LOG_DIR"/xcp_d/*.done 2>/dev/null | wc -l)
echo "  FC/ALFF: $(ls "$FD"/fc/*.npy 2>/dev/null | wc -l) / $nx subject xong XCP-D"
echo "  MIND:    $(ls "$L"/*.done 2>/dev/null | wc -l) / $nf subject xong fMRIPrep   lỗi: $(ls "$L"/*.failed 2>/dev/null | wc -l)   đang chạy: $(pgrep -u "$(id -u)" -fc '02_features/02_mind.py')"
[[ -f $L/_progress.log ]] && tail -2 "$L/_progress.log" | sed 's/^/  /'
if ! pgrep -u "$(id -u)" -f "02_mind.sh --follow" >/dev/null; then
    nm=$(ls "$L"/*.{done,failed} 2>/dev/null | wc -l)
    (( nf > nm )) && echo "  !! CẢNH BÁO: vòng features --follow KHÔNG chạy, $((nf - nm)) subject chờ MIND"
fi

echo "--- Máy ---"
echo "  load: $(cut -d' ' -f1-3 /proc/loadavg) / $(nproc) core   RAM trống: $(free -g | awk '/Mem/{print $7}') GB   đĩa trống: $(df -h "$WORK" | awk 'NR==2{print $4}')"
echo "  container đang chạy: $(docker ps -q 2>/dev/null | wc -l)"
