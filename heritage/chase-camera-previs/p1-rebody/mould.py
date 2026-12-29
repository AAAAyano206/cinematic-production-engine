"""Conform fictional sidewall relief to the loaded casing by local mesh intersections."""
import math,bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector
def install(ob,wheels,mount,bsdf):
    bpy.context.view_layer.update()
    tyre=ob['tire']
    tree=BVHTree.FromObject(tyre,bpy.context.evaluated_depsgraph_get())
    assert tyre.matrix_world.is_identity
    raised=bsdf('mould marks',(.037,.036,.034),.66)
    for wheel in wheels:
        x,y,_=wheel['center'];z=wheel['measured_radius']-wheel['sink'];s=1 if y>0 else -1
        def sample(a,r,d):
            pos,_,idx,_=tree.ray_cast(Vector((x+math.sin(a)*r,y+s*.24,z+math.cos(a)*r)),Vector((0,-s,0)),.21)
            assert idx is not None,(a,r)
            return pos+Vector((0,s*d,0))
        vs=[];fs=[]
        for r in [.237,.249,.291,.299]:
            for k in range(257):
                for dr,d in [(-.001,-.0003),(0,.0012),(.001,-.0003)]:
                    vs.append(sample(2*math.pi*k/256,r+dr,d))
                if k:
                    for t in [0,1]:
                        l=len(vs)-6+t;fs.append((l,l+1,l+4,l+3))
        me=bpy.data.meshes.new('bead');me.from_pydata(vs,[],fs);me.materials.append(raised);mount(me,'casing-rings')
        for phase,text,size in [(.04,'T O U R I N G',.029),(1.74,'RADIAL',.018),(3.25,'215 / 60  R 16',.024),(4.78,'TUBELESS',.019)]:
            f=bpy.data.curves.new('sidewall','FONT');f.body=text;f.size=size;f.align_x='CENTER';f.align_y='CENTER';f.extrude=.00086;f.resolution_u=4
            o=mount(f,'rubber relief');bpy.context.view_layer.update()
            m=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            bpy.data.objects.remove(o,do_unlink=True)
            for pt in m.vertices:
                u,v,h=pt.co
                pt.co=sample(phase-s*u/.27,.27+v,.00055+h)
            m.materials.append(raised);m.update();mount(m,'markings')
