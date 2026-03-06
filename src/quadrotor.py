# src/quadrotor.py
import autograd.numpy as np
from autograd.numpy.linalg import norm
from autograd.numpy.linalg import inv
from autograd import jacobian
import math

class QuadrotorDynamics:
    def __init__(
        self,
        k_drag=0.0,
        k_pos=0.0,
        k_ang_drag=0.0,
        k_yaw_spring=0.0,
        payload_gravity_coeff=None,
    ):
        # Quadrotor parameters
        self.mass = 0.035
        self.J = np.array([[1.66e-5, 0.83e-6, 0.72e-6], 
                          [0.83e-6, 1.66e-5, 1.8e-6], 
                          [0.72e-6, 1.8e-6, 2.93e-5]])
        self.g = 9.81
        self.thrustToTorque = 0.0008
        self.el = 0.046/1.414213562
        self.scale = 65535
        self.kt = 2.245365e-6 * self.scale
        self.km = self.kt * self.thrustToTorque
        
        self.freq = 50.0
        self.dt = 1/50.0  # matches h = 1/freq where freq = 50.0
        
        self.nx = 12
        self.nu = 4

        self.k_drag = self._as_vec3(k_drag)
        self.k_pos = self._as_vec3(k_pos)
        self.k_ang_drag = self._as_vec3(k_ang_drag)
        self.k_yaw_spring = float(k_yaw_spring)
        if payload_gravity_coeff is None:
            payload_gravity_coeff = np.zeros(3)
        self.payload_gravity_coeff = self._as_vec3(payload_gravity_coeff)

        self.thrust_mat = np.array([
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [self.kt, self.kt, self.kt, self.kt],
        ])
        self.torque_mat = np.array([
            [-self.el*self.kt, -self.el*self.kt, self.el*self.kt, self.el*self.kt],
            [-self.el*self.kt, self.el*self.kt, self.el*self.kt, -self.el*self.kt],
            [-self.km, self.km, -self.km, self.km],
        ])
        
        self.hover_thrust = (self.mass * self.g / self.kt / 4) * np.ones(4)

    def dynamics(self, x, u, wind_vec=None):
        # Normalize quaternion at the start
        r = x[0:3]
        q = x[3:7]/norm(x[3:7])
        v = x[7:10]
        omg = x[10:13]
        Q = self.qtoQ(q)
        phi = self.qtorp(q)

        dr = v
        dq = 0.5 * self.L(q) @ self.H @ omg
        
        # Base acceleration
        dv = np.array([0, 0, -self.g]) + (1/self.mass) * Q @ self.thrust_mat @ u
        dv -= (self.k_drag / self.mass) * v
        dv -= (self.k_pos / self.mass) * r
        
        # Add wind acceleration if provided
        if wind_vec is not None:
            dv += wind_vec

        tau_ang_drag = -self.k_ang_drag * omg
        tau_payload = self.payload_gravity_coeff * phi
        tau_yaw_spring = np.array([0.0, 0.0, -self.k_yaw_spring * phi[2]])
        
        domg = inv(self.J) @ (
            -self.hat(omg) @ self.J @ omg
            + self.torque_mat @ u
            + tau_payload
            + tau_ang_drag
            + tau_yaw_spring
        )

        return np.hstack([dr, dq, dv, domg])

    def dynamics_rk4(self, x, u, dt=None, wind_vec=None):
        if dt is None:
            dt = self.dt
            
        # RK4 integration exactly as in reference
        f1 = self.dynamics(x, u, wind_vec)
        f2 = self.dynamics(x + 0.5*dt*f1, u, wind_vec)
        f3 = self.dynamics(x + 0.5*dt*f2, u, wind_vec)
        f4 = self.dynamics(x + dt*f3, u, wind_vec)
        
        xn = x + (dt/6.0)*(f1 + 2*f2 + 2*f3 + f4)
        xnormalized = xn[3:7]/norm(xn[3:7])
        
        return np.hstack([xn[0:3], xnormalized, xn[7:13]])
          

    def get_linearized_dynamics(self, x_ref, u_ref):
        """Get linearized dynamics matrices around reference point"""
        A_jac = jacobian(self.dynamics_rk4, 0)

        #print elements of A_jac 13 by 13 

        B_jac = jacobian(self.dynamics_rk4, 1)

        
        A = A_jac(x_ref, u_ref)
        B = B_jac(x_ref, u_ref)

        # print(A)
        # print(B)
        
        return self.E(x_ref[3:7]).T @ A @ self.E(x_ref[3:7]), self.E(x_ref[3:7]).T @ B

    @staticmethod
    def hat(v):
        return np.array([[0, -v[2], v[1]],
                        [v[2], 0, -v[0]],
                        [-v[1], v[0], 0]])

    @staticmethod
    def _as_vec3(value):
        arr = np.asarray(value)
        if arr.shape == ():
            return np.full(3, arr)
        if arr.shape == (3,):
            return arr
        raise ValueError("Expected a scalar or length-3 array-like value")

    @staticmethod
    def spectral_shaping_defaults():
        return {
            "k_drag": np.array([0.02, 0.02, 0.02]),
            "k_pos": np.array([0.03, 0.03, 0.03]),
            "k_ang_drag": np.array([1.0e-6, 1.0e-6, 1.0e-6]),
            "k_yaw_spring": 5.0e-6,
            "payload_gravity_coeff": np.array([5.0e-6, 5.0e-6, 0.0]),
        }

    @staticmethod
    def L(q):
        s = q[0]
        v = q[1:4]
        return np.vstack([
            np.hstack([s, -v]),
            np.hstack([v.reshape(3,1), s*np.eye(3) + QuadrotorDynamics.hat(v)])
        ])

    # Constants
    T = np.diag([1.0, -1, -1, -1])
    H = np.vstack([np.zeros((1,3)), np.eye(3)])

    @classmethod
    def qtoQ(cls, q):
        return cls.H.T @ cls.T @ cls.L(q) @ cls.T @ cls.L(q) @ cls.H

    @classmethod
    def G(cls, q):
        return cls.L(q) @ cls.H

    @staticmethod
    def rptoq(phi):
        return (1./math.sqrt(1 + phi.T @ phi)) * np.hstack([1, phi])

    @staticmethod
    def qtorp(q):
        return q[1:4]/q[0]

    @classmethod
    def E(cls, q):
        return np.vstack([
            np.hstack([np.eye(3), np.zeros((3,3)), np.zeros((3,6))]),
            np.hstack([np.zeros((4,3)), cls.G(q), np.zeros((4,6))]),
            np.hstack([np.zeros((6,3)), np.zeros((6,3)), np.eye(6)])
        ])

   
