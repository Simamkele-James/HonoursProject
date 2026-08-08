import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from numba import njit

""" METHODS """

@njit
def H(x, y, px, py, A, B, E):
 
    return 1/2*(px**2 + py**2) -E*(x**2 + y**2) + A*(x**6 + y**6) + B*(x**4*y**2 + x**2*y**4)

@njit
def dVdx(x, y, A, B, E):
    return -2*E*x + 6*A*x**5 + B*(4*x**3*y**2 + 2*x*y**4)

@njit
def dVdy(x, y, A, B, E):
    return  -2*E*y + 6*A*y**5 + B*(4*y**3*x**2 + 2*y*x**4)

@njit
def dTdpx(px, py):
    return px

@njit
def dTdpy(px, py):
    return py

@njit
def Vxx(x, y, A, B, E):
    return -2*E + 30*A*x**4 + B*(12*x**2*y**2 + 2*y**4)

@njit
def Vyy(x, y, A, B, E):
    return -2*E + 30*A*y**4 + B*(12*x**2*y**2 + 2*x**4)

@njit
def Vxy(x, y, A, B, E):
    return 8*B*(x**3*y + x*y**3)



@njit
def flowA_TM(x0,y0,px0, py0, dx0, dy0, dpx0, dpy0, dx1, dy1, dpx1, dpy1, tau):
    """
    A-flow:
        xdot  = px
        ydot  = py
        pxdot = 0
        pydot = 0

    Tangent flow:
        dxdot  = dpx
        dydot  = dpy
        dpxdot = 0
        dpydot = 0
    """

    # orbit
    x = x0 + tau*px0
    y = y0 + tau*py0

    # tangent vector
    dx = dx0 + tau*dpx0
    dy = dy0+ tau*dpy0

    ddx1 = dx1 + tau*dpx1
    ddy1 = dy1 + tau*dpy1


    return x, y,px0, py0, dx, dy, dpx0, dpy0, ddx1, ddy1, dpx1, dpy1

@njit
def flowB_TM(x0, y0,px0, py0, dx0, dy0, dpx0, dpy0, dx1, dy1, dpx1, dpy1, tau, A, B, E):
    """
    B-flow:
        xdot  = 0
        ydot  = 0
        pxdot = -Vx
        pydot = -Vy

    Tangent flow:
        dxdot  = 0
        dydot  = 0
        dpxdot = -(Vxx*dx + Vxy*dy)
        dpydot = -(Vxy*dx + Vyy*dy)
    """

    # Hessian evaluated at frozen coordinates
    vxx = Vxx(x0, y0, A, B, E)
    vyy = Vyy(x0, y0, A, B, E)
    vxy = Vxy(x0, y0, A, B, E)

    # orbit
    px = px0 -  tau*dVdx(x0, y0, A, B, E)
    py = py0 -  tau*dVdy(x0, y0, A, B, E)

    # tangent vector
    dpx = dpx0 - tau*(vxx*dx0 + vxy*dy0)
    dpy = dpy0 - tau*(vxy*dx0 + vyy*dy0)

    ddpx1 = dpx1 - tau*(vxx*dx1 + vxy*dy1)
    ddpy1 = dpy1 - tau*(vxy*dx1 + vyy*dy1)

    return x0, y0,px, py, dx0, dy0, dpx, dpy, dx1, dy1, ddpx1, ddpy1



@njit
def ABA864_TM(x0, y0,px0, py0, dx0, dy0, dpx0, dpy0, dx10, dy10, dpx10, dpy10, tau, A, B, E, a1, a2, a3, a4, b1, b2, b3, b4):
    
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x0, y0,px0, py0, dx0, dy0, dpx0, dpy0,dx10, dy10, dpx10, dpy10,  a1*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1, b1*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a2*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b2*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a3*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b3*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a4*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b4*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a4*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b3*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a3*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b2*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a2*tau)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowB_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,b1*tau, A, B, E)
    x, y,px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1 = flowA_TM(x, y,px, py, dx, dy, dpx, dpy,dx1, dy1, dpx1, dpy1,a1*tau)

    return x, y, px, py, dx, dy, dpx, dpy, dx1, dy1, dpx1, dpy1


@njit
def random_unit_vectors(dim=4):
    # First random unit vector
    v1 = np.random.randn(dim)
    v1 /= np.linalg.norm(v1)

    # Second random vector
    v2 = np.random.randn(dim)

    # Remove the component parallel to v1 (Gram-Schmidt)
    v2 -= np.dot(v2, v1) * v1

    # Normalize
    v2 /= np.linalg.norm(v2)

    return v1, v2

############## Main Program #################
A, E = 0.25, -10**(-6)


tau = 0.05  # time step
steps = 15000

y0 = 0 
H0 = 2

x0 = np.linspace(-1.41, 1.41, 10)
px0 = np.linspace(-2, 2, 10)




def run_for_B(B_val):
    a1 = 0.0711334264982231177779387300061549964174
    a2 = 0.241153427956640098736487795326289649618
    a3 = 0.521411761772814789212136078067994229991
    a4 = -0.333698616227678005726562603400438876027
    b1 = 0.183083687472197221961703757166430291072
    b2 = 0.310782859898574869507522291054262796375
    b3 = -0.0265646185119588006972121379164987592663
    b4 = 0.0653961422823734184559721793911134363710 
    B = B_val
    print(f"Running B = {B}")


    sali_all = []
    orbits = []
    times = np.array([])
    
    for x in [-1.339146,-1.324975,-1.41,-0.251256]:
        for px in [-0.371859,0.693467,0.954774,-0.231156,0.251256]:

            if (x,px) not in [(-1.339146,-0.371859), (-1.41,-0.251256)]:
                continue
            py2 = 2*H0 - px**2 + 2*E*x**2 - 2*A*x**6
            if py2 < 0:
                print("WUZ HERE")
                continue

            orbit = []  # holds (current sali at time T, time T)

            py = np.sqrt(py2)
            sol0 = np.array([x, y0, px, py])

            w1, w2 = random_unit_vectors()
            for _ in range(steps):
                
                sol0[0],sol0[1], sol0[2], sol0[3] ,w1[0], w1[1],w1[2], w1[3], w2[0], w2[1], w2[2], w2[3] = ABA864_TM(sol0[0], sol0[1], sol0[2], sol0[3], w1[0], w1[1], w1[2], w1[3],w2[0], w2[1], w2[2], w2[3], tau, A, B, E, a1, a2, a3, a4, b1, b2, b3, b4)
                

                w1 /= np.linalg.norm(w1)
                w2 /= np.linalg.norm(w2)

                sali = min(np.linalg.norm(w1+w2), np.linalg.norm(w1-w2))
                if sali <= 1e-16:
                    for i in range(_, steps):
                        orbit.append(1e-16)
                    
                    break
                
                
                orbit.append(sali)
            orbits.append(np.array(orbit))
            sali_all.append(orbit[-1])
        
  
    orbits = np.array(orbits)
    # end of straight line def
    for count in range(1, steps+1):
        times = np.append(times, count * tau)
    
    sali_all = np.array(sali_all)
    sali_all[sali_all <= 1e-16] = 1e-16
    log_sali = np.log10(sali_all)


    cmap = plt.cm.plasma
    norm = mcolors.Normalize(vmin=-12, vmax=0)

    fig, ax = plt.subplots()

    for i, orbit in enumerate(orbits):
        t = times[:len(orbit)]
        sali_vals = orbit

        mask = (sali_vals > 0) & (t > 1)
        if np.any(mask):
            color = cmap(norm(log_sali[i]))
            ax.semilogy(t[mask], sali_vals[mask], color=color, alpha=0.6)

    #ax.semilogy(tline, yline)
    ax.set_xlim(left=10)
    ax.set_ylim(1e-16, np.sqrt(2))

    # create colorbar properly
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    fig.colorbar(sm, ax=ax)   #
    plt.xlabel("Time")
    plt.ylabel("SALI")
    plt.title("SALI vs Time (log-log)")

    plt.savefig(f"SALI_VS_TIME/color_sali_B_{B:.3f}.png", dpi=300)
    plt.close(fig)

from multiprocessing import Pool, cpu_count

B_vals = np.linspace(0.1, 0.75, 1)

if __name__ == "__main__":
    with Pool(cpu_count()) as pool:
        pool.map(run_for_B, B_vals)