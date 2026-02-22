def build_chexpert_chinese_report(row):
    age = row['Age']
    view = "正位" if row['Frontal/Lateral'] == 0 else "侧位"
    
    ap_pa_val = row['AP/PA']
    position_map = {0: "前后位", 1: "后前位", 2: "体位未标注"}
    position = position_map.get(ap_pa_val, "未知体位")
    
    sentences = []
    if view == "正位":
        sentences.append(f"患者年龄{age}岁，胸部X光片为正位{position}拍摄。")
    else:
        sentences.append(f"患者年龄{age}岁，胸部X光片为侧位拍摄。")
    sentences.append("患者胸部X光片检查结果如下：")
    
    # 所有疾病完整状态
    disease_mapping = {
        'Enlarged Cardiomediastinum': '纵隔增宽',
        'Cardiomegaly': '心脏扩大',
        'Lung Opacity': '肺部模糊影',
        'Lung Lesion': '肺部病变',
        'Edema': '肺水肿',
        'Consolidation': '肺实变',
        'Pneumonia': '肺炎',
        'Atelectasis': '肺不张',
        'Pneumothorax': '气胸',
        'Pleural Effusion': '胸腔积液',
        'Pleural Other': '其他胸膜异常',
        'Fracture': '骨折',
        'Support Devices': '支持性医疗设备'
    }
    
    label_text = {0: "未标注", 1: "不确定", 2: "不存在", 3: "存在"}
    
    for eng, ch in disease_mapping.items():
        val = row[eng]
        status = label_text.get(val, "未知")
        sentences.append(f"{ch}：{status};")
    output = " ".join(sentences)
    output = output[:-1] + "。"  # 替换最后一个分号为句号
    return output