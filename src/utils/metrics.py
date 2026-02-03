import numpy as np

def age_mae(y_true, y_pred):
    y_true= np.array(y_true)
    y_pred=np.array(y_pred)

    return np.mean(np.abs(y_true - y_pred))


def gender_accuracy(y_true, y_pred):
    y_true= np.array(y_true)
    y_pred= np.array(y_pred)
    return np.mean(y_true == y_pred)

def binary_accuracy(y_true, y_pred):
    y_true= np.array(y_true)
    y_pred= np.array(y_pred)
    return np.mean(y_true == y_pred)

def precision(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    tp = np.sum((y_true == 1)& (y_pred ==1))
    fp = np.sum((y_true == 0)& (y_pred == 1))
    return tp /(tp + fp + 1e-8)

def recall(y_true, y_pred):
    y_true= np.array(y_true)
    y_pred= np.array(y_pred)
    tp = np.sum((y_true == 1)& (y_pred ==1))
    fn = np.sum((y_true == 1)& (y_pred == 0))
    return tp /(tp + fn + 1e-8)

def iou(box_a, box_b):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    union_area = box_a_area + box_b_area - inter_area
    return inter_area / (union_area + 1e-8)
