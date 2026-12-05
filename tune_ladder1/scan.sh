for w in "lf_a=3,lf_b=15" "lf_a=5,lf_b=20" "lf_a=8,lf_b=25"; do for tc in 400 1000; do for lf in 0.05 0.1; do for b in 2 5; do
python3 q_tmp.py "hall=True,$w,tau_c=$tc,lift_floor=$lf,beta=$b"; done; done; done; done
