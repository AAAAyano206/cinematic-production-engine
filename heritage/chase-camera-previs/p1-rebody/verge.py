"""Smooth metric transition from measured-scale foreground to a distant photographic verge."""
def install(floor):
    nt=floor.data.materials[0].node_tree
    link=nt.links.new
    pos=next(n for n in nt.nodes if n.type=='NEW_GEOMETRY')
    # Same panorama centre as the enclosing 30 m wall. Do not paint over any vehicle pixels.
    v=next(n for n in nt.nodes if n.type=='VECT_MATH' and n.operation=='SUBTRACT')
    v.inputs[1].default_value=(0,0,4.3)
    blend=next(n for n in nt.nodes if n.type=='MAP_RANGE')
    blend.interpolation_type='SMOOTHERSTEP'
    blend.inputs[1].default_value=6.8
    blend.inputs[2].default_value=18.
    mix=next(n for n in nt.nodes if n.type=='MIX_SHADER')
    link(mix.outputs[0],nt.nodes['Material Output'].inputs[0])
