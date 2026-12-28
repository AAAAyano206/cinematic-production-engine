"""Counterfactual rerenders at fixed surface, camera and random seed."""
def split(mats,kind):
    for k in ['glass','windshield']:
        nt=mats[k].node_tree
        pane=next(v for v in nt.nodes if v.type=='BSDF_GLASS')
        out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output)
        mix=out.inputs['Surface'].links[0].from_node
        assert mix.type=='MIX_SHADER' and mix.inputs[1].links[0].from_node==pane
        port=mix.inputs[1]
        if kind=='transmit':
            node=nt.nodes.new('ShaderNodeBsdfRefraction')
            node.inputs['IOR'].default_value=1.52
            node.inputs['Color'].default_value=pane.inputs['Color'].default_value
        else:
            node=nt.nodes.new('ShaderNodeBsdfAnisotropic')
        node.inputs['Roughness'].default_value=.014
        nt.links.new(node.outputs[0],port)
