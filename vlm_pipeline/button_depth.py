"""Button ROI statistics and a review image; no robot control or guessed depth."""
import base64
import io
import math
import re
from PIL import Image, ImageDraw
from Verification.services.region_geometry import normalize_polygon


def wants_button_depth(question):
    text=question.lower()
    target=r'(?:按钮|按键|旋钮|开关)'
    return bool(re.search(
        target+r'(?:的|内部|区域|表面|中心|平均|实际|到相机|距相机|离相机|离摄像头|\s){0,8}(?:深度|距离|多远)'
        r'|(?:深度|距离)\s*(?:of|to)\b.{0,60}\b(?:button|knob|switch)\b'
        r'|\b(?:depth|distance|how far)\b.{0,80}\b(?:button|knob|switch)\b'
        r'|\b(?:button|knob|switch)\b.{0,40}\b(?:depth|distance)\b',text))


def localization_subject(question):
    """Strip the measurement task before asking vision to find the named object.

    Keep quoted labels literally, including a button actually named "Depth".
    Never turn a vision refusal into a fabricated region.
    """
    quoted=[]
    def protect(match):
        quoted.append(match.group(0));return f'LABELTOKEN{len(quoted)-1}X'
    text=re.sub(r'"[^"\n]+"|“[^”\n]+”|「[^」\n]+」|\'[^\'\n]+\'',protect,question)
    text=re.sub(r'^(?:请|帮我|我想知道|我需要知道|告诉我|获取|测量|计算|查询|分析|一下|\s)+','',text)
    text=re.sub(r'(?:的|内部|表面|区域|中心|平均|实际|到相机|距相机|离相机|离摄像头|离镜头|有|大概|大约|\s)*(?:深度(?!按钮|按键)|距离|多远).*$', '',text)
    text=re.sub(r'^(?:what\s+is\s+)?(?:the\s+)?(?:average\s+)?(?:depth|distance)\s+(?:of|to)\s+', '',text,flags=re.I)
    text=re.sub(r'^how\s+far\s+(?:is|away\s+is)\s+', '',text,flags=re.I)
    text=re.sub(r'\s+(?:from\s+(?:the\s+)?camera|(?:average\s+)?depth|distance)\b.*$', '',text,flags=re.I)
    for i,label in enumerate(quoted):text=text.replace(f'LABELTOKEN{i}X',label)
    return text.strip(' 。？?！!，,;；') or '未明确指定目标，请说明需要提供具体名称或位置'


def inner_polygon(polygon,width,height):
    # Homothetic shrink preserves the validated convex boundary. Never enlarge a tiny ROI.
    cx=sum(p[0] for p in polygon)/len(polygon)
    cy=sum(p[1] for p in polygon)/len(polygon)
    points=[[round(cx+.65*(x-cx)),round(cy+.65*(y-cy))] for x,y in polygon]
    points=normalize_polygon({'polygon':points},width,height)
    if min(max(p[i] for p in points)-min(p[i] for p in points) for i in (0,1))<4:
        raise ValueError('按钮在图中太小，内部像素不足；请靠近拍摄或提高分辨率后重新附图')
    # Rounded vertices must still lie strictly within the original convex polygon.
    for x,y in points:
        signs=[]
        for i,(ax,ay) in enumerate(polygon):
            bx,by=polygon[(i+1)%len(polygon)]
            cross=(bx-ax)*(y-ay)-(by-ay)*(x-ax)
            if abs(cross)<math.hypot(bx-ax,by-ay)*.5:
                raise ValueError('按钮边界过窄，无法可靠选取内部测深区域')
            signs.append(cross>0)
        if not (all(signs) or not any(signs)):
            raise ValueError('按钮内部区域超出边界，请重新定位')
    return points


def depth_quality(region):
    median=region.get('median_depth_mm')
    if (region.get('valid_samples',0)<10 or median is None or
            not math.isfinite(median) or median<=0):
        return '按钮内部有效深度不足，未得到可靠深度。'
    if region.get('valid_fraction',0)<.35:
        return '按钮内部有效深度覆盖率低于 35%，未得到可靠深度。'
    low,high=region.get('p10_depth_mm'),region.get('p90_depth_mm')
    if low is None or high is None or not all(math.isfinite(x) for x in (low,high)):
        return '按钮内部深度分布不完整，未得到可靠深度。'
    if high-low>max(15.,median*.03):
        return '按钮内部深度分布过于分散，可能混入背景或存在反光；未得到可靠深度。'
    return None


def preview(picture,outer,inner,name,captured_at,status):
    marked=picture.copy()
    draw=ImageDraw.Draw(marked)
    stroke=max(2,round(min(picture.size)/240))
    draw.line([tuple(p) for p in outer+[outer[0]]],fill='#00d5ed',width=stroke)
    if inner:
        draw.line([tuple(p) for p in inner+[inner[0]]],fill='#ffb000',width=stroke)
    marked.thumbnail((1000,1000),Image.Resampling.LANCZOS)
    out=io.BytesIO();marked.save(out,format='PNG')
    return {'image':'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode(),
            'image_size':list(picture.size),'target_polygon':outer,'sample_polygon':inner,
            'name':name,'captured_at':captured_at,'status':status}


def format_button(result,outer,inner,width,height,name,reason=None,certainty_missing=False):
    r=result['region']
    lines=[f'目标：{name}。请核对下方标注图：青色为 AI 估计的按钮边界，橙色为实际取深度的内部区域。']
    if certainty_missing:lines.append('模型未报告可辨程度，此处仅为候选区域统计，不能确认认对了按钮。')
    if reason:
        lines.append(reason+' 本次不报告按钮距离；请核对标注或更新画面。')
    else:
        lines.append(f"按钮内部候选区域的深度 Z（中位数）：{r['median_depth_mm']:.2f} mm；平均深度：{r['mean_depth_mm']:.2f} mm。")
        lines.append(f"10%～90% 分位：{r['p10_depth_mm']:.2f}～{r['p90_depth_mm']:.2f} mm。数值通过区域质量检查，不代表 AI 已正确识别目标或达到检定精度。")
    lines.extend([
        f"有效样本：{r['valid_samples']} / {r['region_pixels']}（{r['valid_fraction']:.1%}）。无效值不参与统计，不填补空洞。",
        '取样方式：边界向内部缩至原尺寸约 65%，减少按钮边缘和面板背景的影响；采用中位数作为主要读数。',
        f'本地质量条件：至少 10 个有效样本，覆盖率至少 35%，10%～90% 深度跨度不超过 15 mm 与中位数 3% 中的较大值。',
        f'原附图尺寸：{width}×{height}；实际取样顶点（像素，左上原点）：{inner}。',
        '深度来自同一快照的原始深度及厂家彩色／深度映射，不由 AI 猜测，也不从伪彩图颜色读取。',
        'Z 表示沿彩色相机光轴的深度，不是机械臂坐标，也不是按压行程；无需手眼标定。双流未硬件同步，拍摄时应保持静止。',
        '快照采集时间：'+result['captured_at']+'（本次附图，非实时读数）。'])
    mapped=r.get('depth_region')
    if mapped:
        lines.insert(-1, f"对应原生深度图区域：图像尺寸 {mapped['image_size'][0]}×{mapped['image_size'][1]}，外接框 {mapped['bounding_box']}，区域顶点 {mapped['polygon']}。")
    return '\n\n'.join(lines)
