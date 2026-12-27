"""Validate one frozen RGB/depth observation; never infer registration from matching sizes."""
import math
from datetime import datetime, timezone


def metadata(value, color_size, depth_size):
    if not isinstance(value,dict):
        raise ValueError('双图分析缺少采集元数据，请重新附图')
    rotation=value.get('rotation',0)
    if type(rotation) is not int or rotation not in (0,90,180,270):
        raise ValueError('画面旋转角度无效')
    for key, actual in [('color_size',color_size),('depth_size',depth_size)]:
        size=value.get(key)
        if (not isinstance(size,list) or len(size)!=2 or
                any(type(n) is not int or n<1 or n>6000 for n in size)):
            raise ValueError('双图原始尺寸无效')
        expected=list(reversed(size)) if rotation%180 else size
        if expected!=list(actual):
            raise ValueError('双图尺寸与旋转元数据不一致，请重新取帧')
    aligned=value.get('aligned')
    if aligned not in (False, True) or value.get('hardware_synchronized') not in (False, None):
        raise ValueError('当前相机尚未校验双图对齐与硬件同步，不接受已对齐声明')
    if aligned is True and (value.get('alignment_target') != 'color' or not isinstance(value.get('intrinsics'), dict)):
        raise ValueError('当前相机尚未校验双图对齐与硬件同步，不接受已对齐声明')
    captured=value.get('captured_at')
    try:
        stamp=datetime.fromisoformat(captured.replace('Z','+00:00'))
        if stamp.tzinfo is None: raise ValueError()
        age=(datetime.now(timezone.utc)-stamp).total_seconds()
        if age < -60: raise ValueError()
    except (TypeError,ValueError,AttributeError):
        raise ValueError('采集时间无效，请重新附上画面') from None
    def number(key, maximum, nullable=False):
        n=value.get(key)
        if nullable and n is None:return None
        if type(n) not in (int,float) or not math.isfinite(n) or not 0<=n<=maximum:
            raise ValueError('深度测量元数据无效：'+key)
        return n
    result={'source':'RGB-D SDK color-aligned depth + color' if aligned else 'Orbbec SDK native depth + color',
            'image_order':['color','depth_preview'],
            'captured_at':captured,'age_seconds':round(max(0,age),1),'historical_snapshot':age>2,
            'rotation_clockwise':rotation,'native_color_size':value['color_size'],
            'native_depth_size':value['depth_size'],'aligned':bool(aligned),'hardware_synchronized':False,
            'native_depth_center_mm':number('center_depth_mm',100000,True),
            'valid_fraction':number('valid_fraction',1),
            'preview_range_mm':[200,3000], 'preview_colormap':'TURBO; red near, blue far, black invalid; saturated outside 200..3000 mm',
            'pixel_to_robot_xyz_available':False,
            'measurement_scope':('Depth is SDK-aligned to the color camera frame; hardware exposure is not synchronized.'
                                 if aligned else 'Native depth plane only. No color-button depth association without registration.')}
    grid=value.get('depth_grid')
    if grid is not None:
        if not isinstance(grid,dict) or grid.get('cols')!=16 or grid.get('rows')!=12:
            raise ValueError('深度分区尺寸无效')
        cells=grid.get('median_mm');valid=grid.get('valid_fraction')
        if not isinstance(cells,list) or not isinstance(valid,list) or len(cells)!=192 or len(valid)!=192:
            raise ValueError('深度分区数据不完整')
        for distance,fraction in zip(cells,valid):
            if (type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0<=fraction<=1
                    or (distance is not None and (type(distance) not in (int,float) or not math.isfinite(distance) or not 0<distance<=100000))
                    or (fraction==0 and distance is not None) or (fraction>0 and distance is None)):
                raise ValueError('深度分区测量值无效')
        result['native_depth_grid']={'cols':16,'rows':12,'order':'row-major, unrotated native depth image',
                                     'median_mm':cells,'valid_fraction':valid}
    return result
