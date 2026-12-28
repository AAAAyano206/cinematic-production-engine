"""Physical inner panels. No image compositing. Supplementary surfaces are unmeasured."""
import bpy,numpy as np,math
def build(mats,ob,variant):
    paint=ob['paint'].data;paint.materials.append(mats['grille'])
    xyz=np.empty(len(paint.vertices)*3,'f');paint.vertices.foreach_get('co',xyz)
    xyz=xyz.reshape(-1,3)
    ids=np.empty(len(paint.loops),'i');paint.loops.foreach_get('vertex_index',ids)
    X,Y,Z=xyz[ids.reshape(-1,3)].mean(1).T
    y=np.abs(Y)
    vent=(X>2.03)&(Z>.25)&(Z<.449)&(y>.605+.51*(Z-.25))&(y<.768-.027*(Z-.25))
    if variant<9:paint.polygons.foreach_set('material_index',vent.astype('i'))
    for o in bpy.context.scene.objects:
        if 'trim51_bpillar' in o.name:
            for v in o.data.vertices:
                if v.co.z<.989:v.co.z+=.014
                v.co.y*=.993
    for wheel in mats['wheel_log']:
        cx,cy,_=wheel['center'];cz=wheel['measured_radius']-wheel['sink']
        side=1 if cy>0 else -1
        seg=80;v=[];f=[]
        for k in range(seg+1):
            a=-.435+(math.pi+.87)*k/seg
            for r,s in [(.39,.51),(.389,.795),(.399,.842),(.432,.846)]:
                v.append((cx+math.cos(a)*r,s*side,cz+math.sin(a)*r))
            if k:
                for j in range(k*4-4,k*4-1):f.append((j,j+4,j+5,j+1))
        mesh=bpy.data.meshes.new('arch');mesh.from_pydata(v,[],f);mesh.materials.append(mats['black'])
        o=bpy.data.objects.new('well-'+str(wheel['id']),mesh)
        bpy.context.scene.collection.objects.link(o)
    if variant>=8:
        for key,val in [('alloy',.28),('chrome',.18)]:
            m=mats[key].node_tree.nodes['Principled BSDF']
            m.inputs['Roughness'].default_value=val
