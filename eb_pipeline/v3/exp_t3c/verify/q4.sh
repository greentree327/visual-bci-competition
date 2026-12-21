cd /home/user/work/exp_t3c/verify
while pgrep -f "bash q2b.sh" >/dev/null; do sleep 5; done
python v8_wfm5.py mice2 0 > m_mice2_0.log 2>&1
python v8_wfm5.py mice1 0 > m_mice1_0.log 2>&1
echo done > q4.done
