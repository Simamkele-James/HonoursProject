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


#################### Main Program #########################
A, E = 0.25, -10**(-6)

tau = 0.05  # time step
steps = 10000

y0 = 0
H0 = 2


x0 = np.linspace(-1.41, 1.41, 200)
px0 = np.linspace(-2, 2, 200)

def run_for_B(B_val):
    # make B global 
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


    regular_orbits = []
    chaotic_orbits = []
    for x in x0:
        for px in px0:

            py2 = 2*H0 - px**2 + 2*E*x**2 - 2*A*x**6
            if py2 < 0:
                continue

            py = np.sqrt(py2)
            sol0 = np.array([x, y0, px, py])

            w1, w2 = random_unit_vectors()
            for _ in range(steps):
                
                sol0[0],sol0[1], sol0[2], sol0[3] ,w1[0], w1[1],w1[2], w1[3], w2[0], w2[1], w2[2], w2[3] = ABA864_TM(sol0[0], sol0[1], sol0[2], sol0[3], w1[0], w1[1], w1[2], w1[3],w2[0], w2[1], w2[2], w2[3], tau, A, B, E, a1, a2, a3, a4, b1, b2, b3, b4)
                

                w1 /= np.linalg.norm(w1)
                w2 /= np.linalg.norm(w2)

                sali = min(np.linalg.norm(w1+w2), np.linalg.norm(w1-w2))
                if sali <= 1e-12:
                    break
                
        
            if np.log10(sali) > -10 :
                regular_orbits.append(np.array([x, y0, px, py, np.log10(sali)]))
            else:
                chaotic_orbits.append(np.array([x, y0 ,px, py, np.log10(sali)]))
    
    with open("DiscriminatePlots/200x200/chaotic_orbit_table_B="+str(B)+".txt", "w") as f:
        f.write(f"{'x':>12} {'y':>12} {'px':>12} {'py':>12} {'log10(SALI)':>15}\n")
        f.write("-"*65 + "\n")

        for row in chaotic_orbits:
            f.write(f"{row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f} "
                    f"{row[3]:12.6f} {row[4]:15.6f}\n")
            
        f.close()
    
    with open("DiscriminatePlots/200x200/regular_orbit_table_B="+str(B)+".txt", "w") as g:
        
        g.write(f"{'x':>12} {'y':>12} {'px':>12} {'py':>12} {'log10(SALI)':>15}\n")
        g.write("-"*65 + "\n")

        for row in regular_orbits:
            g.write(f"{row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f} "
                    f"{row[3]:12.6f} {row[4]:15.6f}\n")
        
        g.close()
    


    
from multiprocessing import Pool, cpu_count

B_vals = np.linspace(0.1, 0.75, 10)

if __name__ == "__main__":
    with Pool(cpu_count()) as pool:
        pool.map(run_for_B, B_vals)