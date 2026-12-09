import math

def spend(C,U,H,pmax):
    """Exact maximizer of p*(min(H,sqrt(U*(U+C-p)))-U) if H>U;
    if H<=U take maximal feasible p, since next step is insensitive."""
    if C<=0 or pmax<=0:return 0.
    if H<=U:return min(C,pmax)
    z=math.sqrt(4+3*C/U)
    pstar=C*(2/3)*(1-1/(z+2))
    pcap=0.
    if H<math.sqrt(U)*math.sqrt(U+C):
        pcap=max(0.,C-(H-U)*(H/U+1))
    return min(C,pmax,max(pstar,pcap))
