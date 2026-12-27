"""Normalize explicitly described image geometry, never guess coordinate units."""
import math
from PIL import Image


def model_canvas(picture):
    """Map the entire frame to a known square, without padding or cropping.

    Only the model's localization image changes aspect ratio. Depth and displayed
    images remain original; independent x/y scales exactly invert this mapping.
    """
    w,h=picture.size
    return picture.resize((1000,1000),Image.Resampling.LANCZOS),{
        'left':0,'top':0,'width':1000,'height':1000,'source_width':w,'source_height':h}


def from_model_canvas(polygon,transform):
    x,y=transform['left'],transform['top'];w,h=transform['width'],transform['height']
    if any(not x<=p[0]<=x+w or not y<=p[1]<=y+h for p in polygon):
        raise RegionBoundaryError('目标边界落在补边区，请只定位原图中的可见目标')
    value={'polygon':[[p[0]-x,p[1]-y] for p in polygon],'image_size':[w,h]}
    return normalize_polygon(value,transform['source_width'],transform['source_height'])


class RegionBoundaryError(ValueError):
    pass


def number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float,str)):
        raise RegionBoundaryError('顶点坐标必须是有限数值')
    try:result=float(value)
    except (ValueError,OverflowError):raise RegionBoundaryError('顶点坐标无法转换为数值') from None
    if not math.isfinite(result):raise RegionBoundaryError('顶点坐标不能为 NaN 或无穷大')
    return result


def normalize_polygon(value,width,height):
    """Return integer displayed-image pixels; rotation is handled by camera service."""
    points=value.get('polygon')
    # Accept a single polygon wrapped in an extra array, but never merge objects.
    if (isinstance(points,list) and len(points)==1 and isinstance(points[0],list)
            and len(points[0])>=3 and isinstance(points[0][0],(list,dict))):
        points=points[0]
    if points is None and 'bbox' in value:
        bbox=value['bbox']
        if value.get('bbox_format')!='xyxy' or not isinstance(bbox,list) or len(bbox)!=4:
            raise RegionBoundaryError('矩形需明确声明 bbox_format=xyxy，不能猜测宽高格式')
        x1,y1,x2,y2=map(number,bbox)
        if x2<=x1 or y2<=y1:raise RegionBoundaryError('矩形宽高必须大于零')
        points=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    if not isinstance(points,list) or not 3<=len(points)<=13:
        raise RegionBoundaryError('polygon 需要 3～12 个边界顶点，可额外重复首点闭合')
    parsed=[]
    for point in points:
        if isinstance(point,dict) and 'x' in point and 'y' in point:point=[point['x'],point['y']]
        if not isinstance(point,list) or len(point)!=2:raise RegionBoundaryError('每个顶点需要 [x,y] 或 {x,y}')
        parsed.append([number(n) for n in point])
    if parsed[-1]==parsed[0]:parsed.pop()
    if not 3<=len(parsed)<=12:raise RegionBoundaryError('去掉闭合点后需有 3～12 个顶点')
    space=value.get('coordinate_space','pixels')
    if space=='normalized_0_1':source_w=source_h=1.
    elif space in ('normalized_0_1000','normalized_1000'):source_w=source_h=1000.
    elif space=='pixels':
        size=value.get('image_size')
        if size is None and ('image_width' in value or 'image_height' in value):
            size=[value.get('image_width'),value.get('image_height')]
        if size is None:size=[width,height]
        if not isinstance(size,list) or len(size)!=2:raise RegionBoundaryError('源图像尺寸声明无效')
        source_w,source_h=map(number,size)
        if any(n<2 or n>12000 or n!=int(n) for n in (source_w,source_h)):
            raise RegionBoundaryError('源图像宽高必须是有效整数')
    else:raise RegionBoundaryError('坐标系不明确；使用 pixels、normalized_0_1 或 normalized_0_1000')
    polygon=[]
    for x,y in parsed:
        if not 0<=x<=source_w or not 0<=y<=source_h:
            raise RegionBoundaryError(f'顶点越界：坐标必须在声明的 0～{source_w:g}、0～{source_h:g} 范围内')
        # A right/bottom boundary at W/H is a valid image edge, not an out-of-view point.
        polygon.append([min(width-1,int(math.floor(x*width/source_w+.5))),
                        min(height-1,int(math.floor(y*height/source_h+.5)))])
    if len({tuple(p) for p in polygon})!=len(polygon):raise RegionBoundaryError('像素取整后顶点重复，区域无法确定')
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    n=len(polygon)
    for i in range(n):
        for j in range(i+1,n):
            if j==i+1 or (i==0 and j==n-1):continue
            a,b=polygon[i],polygon[(i+1)%n];c,d=polygon[j],polygon[(j+1)%n]
            if cross(a,b,c)*cross(a,b,d)<=0 and cross(c,d,a)*cross(c,d,b)<=0:
                raise RegionBoundaryError('区域边界交叉，请沿目标边界顺序返回顶点')
    turns=[cross(polygon[i],polygon[(i+1)%n],polygon[(i+2)%n]) for i in range(n)]
    if any(t==0 for t in turns):raise RegionBoundaryError('边界有共线或退化顶点，请只保留实际拐角')
    if not any(turns) or (any(t>0 for t in turns) and any(t<0 for t in turns)):
        raise RegionBoundaryError('区域不是有效凸多边形，请圈出单一可见表面')
    area=abs(sum(polygon[i][0]*polygon[(i+1)%n][1]-polygon[(i+1)%n][0]*polygon[i][1] for i in range(n)))/2
    if area<4:raise RegionBoundaryError('区域面积过小；如果使用归一化坐标，请明确声明坐标系')
    return polygon
