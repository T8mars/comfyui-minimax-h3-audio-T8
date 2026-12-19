import {createModalAccess} from './modal_ui.mjs';

const labels = {character:'角色外观',location:'地点／布景',pose:'姿态／动作'};
const orientations = {landscape:'横图',portrait:'竖图',square:'方图'};
const element = (tag,text) => {
    const item = document.createElement(tag);
    if (text != null) item.textContent=text;
    return item;
};
const button = (text,fn) => {
    const node=element('button',text);
    node.type='button';
    node.onclick=fn;
    return node;
};
function select(name,options){
    const result=element('select');
    result.setAttribute('aria-label',name);
    for(const [value,label] of options){const option=element('option',label);option.value=value;result.append(option);}
    return result;
}

export function createReferenceBoards(root, ctx){
    const dialog=element('dialog');
    dialog.className='w-reference-boards';
    const header=element('div');
    header.className='o-row o-between o-dialoghead';
    header.append(element('h3','镜头参考板'),button('关闭',()=>dialog.close()));
    const body=element('div');
    body.className='o-dialogbody';
    dialog.append(header,body);
    root.append(dialog);
    const access=createModalAccess(dialog,{root});
    let active='', sourceId='', selectedCell='', controller=null;
    const reset=()=>{controller?.abort();controller=null;};
    dialog.addEventListener('close',()=>{if(!dialog.open)reset();});

    function render(){
        reset();
        const project=ctx.snapshot(), token=ctx.context(), boards=project.doc.referenceBoards||[];
        const shot=project.doc.shots.find(row=>row.id===project.current);
        const fresh=()=>dialog.open&&token===ctx.context()&&ctx.snapshot().current===shot.id;
        const edit=fn=>{
            if(!fresh())return;
            try {ctx.edit(fn);render();}
            catch(error){status.textContent=error.message;}
        };
        const board=boards.find(row=>row.id===active)??boards[0];
        const status=element('p');
        status.setAttribute('role','status');
        const title=element('input');
        title.setAttribute('aria-label','参考板名称');
        title.placeholder='例：候车站点位';title.maxLength=120;
        const purpose=select('新建参考板用途',Object.entries(labels));
        const bar=element('div');bar.className='o-row o-gap w-board-bar';
        const create=button('新建参考板',()=>{
            const name=title.value.trim();
            if(!name){status.textContent='先填写参考板名称。';title.focus();return;}
            const id=ctx.uuid();
            active=id;selectedCell='';sourceId='';
            edit(doc=>(doc.referenceBoards??=[]).push({id,title:name,purpose:purpose.value,cells:[]}));
        });
        bar.append(title,purpose,create);
        body.replaceChildren(element('p','把已登记的照片或提取帧拼在一张板上。每格保留原图；缩略图和整板导出均不参与生成。'),bar,status);
        if(!board){body.append(element('p','目前没有参考板。新建后，从素材库选择图片。'));return;}
        active=board.id;
        const boardSelect=select('切换参考板',boards.map(row=>[row.id,labels[row.purpose]+' · '+row.title]));
        boardSelect.value=active;
        boardSelect.onchange=()=>{active=boardSelect.value;selectedCell='';sourceId='';render();};
        body.append(boardSelect,element('p','当前镜头：'+shot.name+' ｜ 勾选的格子只在此镜头编译中添加用途说明，不修改手写提示词。每种用途可用一格。'));
        const pictures=project.assets.filter(asset=>asset.kind==='image'&&asset.server_path&&asset.sha256&&asset.width&&asset.height);
        const picker=select('选择原图素材',[['','从素材库选照片或提取帧…'],...pictures.map(asset=>[asset.id,asset.name+' · '+asset.width+'×'+asset.height])]);
        picker.value=pictures.some(asset=>asset.id===sourceId)?sourceId:'';
        picker.onchange=()=>{sourceId=picker.value;};
        const label=element('input');label.maxLength=120;
        label.setAttribute('aria-label','格子标签');label.placeholder='格子标签（可选）';
        function original(id){
            const asset=pictures.find(row=>row.id===picker.value);
            if(!asset)throw Error('请先从素材库选一张图片。');
            return {id,asset_id:asset.id,sha256:asset.sha256,width:asset.width,height:asset.height,label:label.value.trim()};
        }
        const currentLink=shot.referenceBoardCells?.[board.purpose];
        const links=(id)=>project.doc.shots.filter(row=>Object.values(row.referenceBoardCells||{}).includes(id));
        const change=element('div');change.className='o-row o-gap w-board-bar';
        const add=button('添加一格',()=>edit(doc=>doc.referenceBoards.find(row=>row.id===active).cells.push(original(ctx.uuid()))));
        const chosen=board.cells.find(row=>row.id===selectedCell);
        const replace=button('更换选中格原图',()=>edit(doc=>{
            const current=doc.referenceBoards.find(row=>row.id===active).cells;
            const i=current.findIndex(row=>row.id===chosen.id);
            const freshCell=original(chosen.id);
            for(const linked of links(chosen.id)){
                const other=Object.entries(linked.referenceBoardCells).filter(([kind])=>kind!==board.purpose).map(([,id])=>id);
                if(boards.flatMap(row=>row.cells).some(cell=>other.includes(cell.id)&&cell.asset_id===freshCell.asset_id))
                    throw Error('有使用此格的镜头已把新原图分配给另一用途。');
            }
            if(Object.keys(freshCell).some(key=>freshCell[key]!==current[i][key])){
                current[i]=freshCell;
                for(const row of doc.shots){
                    if(row.referenceBoardCells?.[board.purpose]===chosen.id)row.rev=(row.rev||0)+1;
                }
            }
        }));
        replace.disabled=!chosen;
        const remove=button('移除选中格',()=>edit(doc=>{
            if(links(chosen.id).length)throw Error('请先在相关镜头取消用这格。');
            const row=doc.referenceBoards.find(row=>row.id===active);
            row.cells=row.cells.filter(cell=>cell.id!==chosen.id);
            selectedCell='';
        }));
        remove.disabled=!chosen||links(chosen.id).length>0;
        if(chosen){
            label.value=chosen.label;
            status.textContent=links(chosen.id).length
                ? '选中格已用于 '+links(chosen.id).length+' 镜；更换原图会更新这些镜头。'
                : '选中格暂未用于任何镜头。';
        }
        change.append(picker,label,add,replace,remove);
        if(!board.cells.length)change.append(button('删除空板',()=>edit(doc=>{
            doc.referenceBoards=doc.referenceBoards.filter(row=>row.id!==active);active='';sourceId='';
        })));
        body.append(change);
        const grid=element('div');grid.className='w-board-grid';body.append(grid);
        const download=element('div');download.className='o-row o-gap w-board-bar';body.append(download);
        const operation=new AbortController();controller=operation;
        const still=()=>fresh()&&controller===operation&&!operation.signal.aborted;
        ctx.inspect(project,board.id,operation.signal).then(view=>{
            if(!still())return;
            for(const [i,cell] of view.cells.entries()){
                const card=element('section');card.className='w-board-cell';
                const selectCell=button((i+1)+' · '+(cell.label||'未命名'),()=>{
                    selectedCell=cell.id;
                    sourceId=cell.available?cell.asset_id:'';
                    render();
                });
                selectCell.setAttribute('aria-pressed',String(chosen?.id===cell.id));
                card.append(selectCell);
                const originalURL=ctx.original(cell.asset_id,cell.sha256);
                const use=button(currentLink===cell.id?'取消本镜引用':'用在当前镜头',()=>edit(doc=>{
                    const row=doc.shots.find(item=>item.id===shot.id);
                    const map=row.referenceBoardCells??={};
                    if(map[board.purpose]===cell.id)delete map[board.purpose];
                    else{
                        const other=Object.entries(map).filter(([kind])=>kind!==board.purpose).map(([,id])=>id);
                        if(boards.flatMap(b=>b.cells).some(c=>other.includes(c.id)&&c.asset_id===cell.asset_id))
                            throw Error('这张原图在本镜另有用途。请换一张图或先取消原用途。');
                        map[board.purpose]=cell.id;
                    }
                    row.rev=(row.rev||0)+1;
                }));
                use.setAttribute('aria-pressed',String(currentLink===cell.id));
                use.disabled=!cell.available&&currentLink!==cell.id;
                const open=element('a','打开原图');
                const showMissing=()=>{
                    if(!still())return;
                    const missing=element('p','原图缺失或字节不匹配');
                    card.querySelector('img')?.replaceWith(missing);
                    open.remove();use.disabled=currentLink!==cell.id;
                };
                if(cell.available){
                    const image=element('img');image.alt=cell.label||'原图预览';
                    image.loading='lazy';image.onerror=showMissing;image.src=originalURL;card.append(image);
                    open.href=originalURL;open.target='_blank';open.rel='noopener';
                }else card.append(element('p','原图缺失或字节不匹配'));
                card.append(element('small',orientations[cell.orientation]+' · '+cell.width+'×'+cell.height+' · '+cell.ratio.join(':')+(cell.source_frame?' · 提取帧':'')));
                card.append(use);
                if(cell.available)card.append(open);
                grid.append(card);
            }
            for(let n=0;n<Math.ceil(view.cells.length/12);n++){
                const exportButton=button('下载拼板 PNG'+(view.cells.length>12?' · 第 '+(n+1)+' 页':''),async()=>{
                    exportButton.disabled=true;
                    try{
                        const blob=await ctx.sheet(project,board.id,n,operation.signal);
                        if(!still())return;
                        const url=URL.createObjectURL(blob), link=element('a');
                        link.href=url;link.download='reference-board-'+(n+1)+'.png';link.click();
                        setTimeout(()=>URL.revokeObjectURL(url),10000);
                    }catch(error){if(still())status.textContent=error.message;}
                    finally{exportButton.disabled=false;}
                });
                download.append(exportButton);
            }
        }).catch(error=>{if(still())status.textContent=error.message;});
    }
    return {open(){active='';selectedCell='';sourceId='';access.show();render();}};
}
