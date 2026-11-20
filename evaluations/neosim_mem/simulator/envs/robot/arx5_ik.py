"""Bounded local ARX-5 IK, used when the current-seed GPU solver fails."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

class ArxLocalIK:
    def __init__(self):
        path=Path(__file__).resolve().parents[2]/"assets/embodiments/arx5/X5_gsmini.urdf"
        root=ET.parse(path).getroot()
        by_child={j.find("child").get("link"):j for j in root.findall("joint")}
        chain=[];link="panda_hand"
        while link!="base_link":
            joint=by_child[link];chain.append(joint);link=joint.find("parent").get("link")
        self.chain=[];lo=[];hi=[]
        for joint in reversed(chain):
            origin=joint.find("origin");matrix=np.eye(4)
            matrix[:3,3]=np.fromstring(origin.get("xyz","0 0 0"),sep=" ")
            matrix[:3,:3]=Rotation.from_euler("xyz",np.fromstring(origin.get("rpy","0 0 0"),sep=" ")).as_matrix()
            axis=None
            if joint.get("type")=="revolute":
                axis=np.fromstring(joint.find("axis").get("xyz"),sep=" ")
                limit=joint.find("limit");lo.append(float(limit.get("lower")));hi.append(float(limit.get("upper")))
            self.chain.append((matrix,axis))
        self.lo=np.asarray(lo);self.hi=np.asarray(hi)

    def fk(self,q):
        result=np.eye(4);k=0
        for origin,axis in self.chain:
            result=result@origin
            if axis is not None:
                turn=np.eye(4);turn[:3,:3]=Rotation.from_rotvec(axis*q[k]).as_matrix()
                result=result@turn;k+=1
        return result

    def solve(self,target,seed):
        def error(q):
            actual=self.fk(q)
            return np.r_[actual[:3,3]-target[:3,3],.15*Rotation.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec()]
        seed=np.clip(np.asarray(seed,dtype=float),self.lo+1e-9,self.hi-1e-9)
        result=least_squares(error,seed,bounds=(self.lo,self.hi),max_nfev=80,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        e=error(result.x)
        if np.linalg.norm(e[:3])>.0005 or np.linalg.norm(e[3:])/.15>.003:
            return None
        return result.x
