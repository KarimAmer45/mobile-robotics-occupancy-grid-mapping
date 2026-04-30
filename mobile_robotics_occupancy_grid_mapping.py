#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
import bresenham as bh

def plot_gridmap(gridmap):
    plt.figure()
    plt.imshow(gridmap, cmap='Greys',vmin=0, vmax=1)
    
def init_gridmap(size, res):
    gridmap = np.zeros([int(np.ceil(size/res)), int(np.ceil(size/res))])
    return gridmap

def world2map(pose, gridmap, map_res):
    origin = np.array(gridmap.shape)/2
    new_pose = np.zeros_like(pose)
    new_pose[0] = np.round(pose[0]/map_res) + origin[0];
    new_pose[1] = np.round(pose[1]/map_res) + origin[1];
    return new_pose.astype(int)

def v2t(pose):
    c = np.cos(pose[2])
    s = np.sin(pose[2])
    tr = np.array([[c, -s, pose[0]], [s, c, pose[1]], [0, 0, 1]])
    return tr    

def ranges2points(ranges):
    # laser properties
    start_angle = -1.5708
    angular_res = 0.0087270
    max_range = 30
    # rays within range
    num_beams = ranges.shape[0]
    idx = (ranges < max_range) & (ranges > 0)
    # 2D points
    angles = np.linspace(start_angle, start_angle + (num_beams*angular_res), num_beams)[idx]
    points = np.array([np.multiply(ranges[idx], np.cos(angles)), np.multiply(ranges[idx], np.sin(angles))])
    # homogeneous points
    points_hom = np.append(points, np.ones((1, points.shape[1])), axis=0)
    return points_hom

def ranges2cells(r_ranges, w_pose, gridmap, map_res):
    # ranges to points
    r_points = ranges2points(r_ranges)
    w_P = v2t(w_pose)
    w_points = np.matmul(w_P, r_points)
    # covert to map frame
    m_points = world2map(w_points, gridmap, map_res)
    m_points = m_points[0:2,:]
    return m_points

def poses2cells(w_pose, gridmap, map_res):
    # covert to map frame
    m_pose = world2map(w_pose, gridmap, map_res)
    return m_pose  

def bresenham(x0, y0, x1, y1):
    l = np.array(list(bh.bresenham(x0, y0, x1, y1)))
    return l
    
def prob2logodds(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(p / (1 - p))
    
def logodds2prob(l):
    l = np.asarray(l, dtype=float)
    probability = np.empty_like(l, dtype=float)
    positive = l >= 0
    probability[positive] = 1 / (1 + np.exp(-l[positive]))
    exp_l = np.exp(l[~positive])
    probability[~positive] = exp_l / (1 + exp_l)
    return probability
    
def inv_sensor_model(cell, endpoint, prob_occ, prob_free):
    cell = np.asarray(cell, dtype=int)
    endpoint = np.asarray(endpoint, dtype=int)
    return prob_occ if np.array_equal(cell, endpoint) else prob_free

def grid_mapping_with_known_poses(poses_raw, ranges_raw, map_res, occ_gridmap, prior, prob_free, prob_occ):
    logodds_gridmap = prob2logodds(occ_gridmap)
    prior_logodds = prob2logodds(prior)
    occ_logodds = prob2logodds(prob_occ)
    free_logodds = prob2logodds(prob_free)
    max_x, max_y = occ_gridmap.shape

    for pose, ranges in zip(poses_raw, ranges_raw):
        pose_cell = poses2cells(pose, occ_gridmap, map_res)[0:2]
        endpoints = ranges2cells(ranges, pose, occ_gridmap, map_res)

        for endpoint in endpoints.T:
            ray = bresenham(pose_cell[0], pose_cell[1], endpoint[0], endpoint[1])
            if ray.size == 0:
                continue

            inside = (
                (ray[:, 0] >= 0)
                & (ray[:, 0] < max_x)
                & (ray[:, 1] >= 0)
                & (ray[:, 1] < max_y)
            )
            ray = ray[inside]
            if ray.size == 0:
                continue

            endpoint_inside = (
                0 <= endpoint[0] < max_x
                and 0 <= endpoint[1] < max_y
            )
            free_cells = ray[:-1] if endpoint_inside else ray
            if free_cells.size:
                logodds_gridmap[free_cells[:, 0], free_cells[:, 1]] += (
                    free_logodds - prior_logodds
                )
            if endpoint_inside:
                logodds_gridmap[endpoint[0], endpoint[1]] += (
                    occ_logodds - prior_logodds
                )

    return logodds2prob(logodds_gridmap)
