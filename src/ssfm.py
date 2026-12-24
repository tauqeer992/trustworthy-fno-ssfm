import numpy as np
NT=1024; T=np.linspace(-40,40,NT,endpoint=False); W=2*np.pi*np.fft.fftfreq(NT,d=T[1]-T[0])
def pulse(P,wid,chirp,shape='gauss'):
    if shape=='gauss': return np.sqrt(P)*np.exp(-(1+1j*chirp)*T**2/(2*wid**2))
    if shape=='sech': return np.sqrt(P)/np.cosh(T/wid)*np.exp(-1j*chirp*T**2/(2*wid**2))
    if shape=='supergauss': return np.sqrt(P)*np.exp(-(1+1j*chirp)*(T/wid)**4/2)
    if shape=='double': return np.sqrt(P/2)*(np.exp(-(T-2*wid)**2/(2*wid**2))+np.exp(-(T+2*wid)**2/(2*wid**2)))*np.exp(-1j*chirp*T**2/(2*wid**2))
    raise ValueError(shape)
def propagate(A,b2,g,steps=400):
    dz=2.0/steps; lin=np.exp(1j*b2*W**2/2*dz); A=A.copy()
    for _ in range(steps):
        A=np.fft.ifft(np.fft.fft(A)*np.sqrt(lin)); A=A*np.exp(1j*g*np.abs(A)**2*dz); A=np.fft.ifft(np.fft.fft(A)*np.sqrt(lin))
    return A
