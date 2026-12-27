// Persistent D1 services; UI drafts are separate from saved server revisions.
import { radarCandidateInputState } from './radar_state.mjs';
import {shotDuration,middleAssetIds,middleInputState,remapMiddleAsset,requiresMiddleProtocol,assertMiddleProtocol,validateMiddleDraft} from './keyframes_state.mjs';
import {controlAssetIds,controlInputState,controlSamplingMode,remapControlAsset,requiresControlProtocol,assertControlProtocol,validateControlProject} from './control_state.mjs';
import {sha256UTF8} from './content_hash.mjs';
import {configurationEvidenceText} from './candidate_diagnostics.mjs';
// Keep the mount point selected by ComfyUI (including /api and subpath proxies).
function directorMount(moduleURL) {
    const local = new URL('.', moduleURL);
    if (local.pathname.endsWith('/minimax_h3_t8/director/ui-modules/')) return new URL('../', local);
    if (local.pathname.endsWith('/minimax_h3_t8/director/')) return local;
    if (/\/extensions\/[^/]+\/director\/$/.test(local.pathname)) {
        return new URL('../../../api/minimax_h3_t8/director/', local);
    }
    return null;
}
export function directorServiceBase(moduleURL) {
    return directorMount(moduleURL) ?? new URL('/api/minimax_h3_t8/director/', moduleURL);
}
export function directorViewEndpoint(pageURL) {
    const base = directorMount(pageURL);
    return base ? new URL('../../view', base) : new URL('/view', pageURL);
}
export function directorUUID() {
    if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
    // getRandomValues is available on ordinary LAN HTTP, unlike randomUUID.
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 15) | 64;
    bytes[8] = (bytes[8] & 63) | 128;
    const hex = [...bytes].map(b => b.toString(16).padStart(2, "0"));
    return [hex.slice(0,4), hex.slice(4,6), hex.slice(6,8), hex.slice(8,10), hex.slice(10)].map(a=>a.join("")).join("-");
}
export function directorSeed(shot, fallback = 26091901) {
    const raw = shot?.seed ?? fallback;
    if (typeof raw === "boolean" || raw === "" || raw == null || !/^[0-9]+$/.test(String(raw))) throw Error("种子必须是非负整数");
    const seed = Number(raw);
    if (!Number.isSafeInteger(seed) || seed < 0) throw Error("种子超出可精确保存的整数范围");
    return seed;
}
export function newDirectorSeed(previous, random = globalThis.crypto) {
    const value = random.getRandomValues(new Uint32Array(1))[0];
    return value === previous ? (value + 1) % 4294967296 : value;
}
export function directorOutputVideos(data) {
    const result = [];
    for (const value of Object.values(data?.outputs || {})) {
        for (const key of ["videos", "gifs", "video"]) {
            if (Array.isArray(value?.[key])) result.push(...value[key]);
        }
        // SafeAVSave reports MP4 under Core's legacy `images` key.
        if (Array.isArray(value?.images)) result.push(...value.images.filter(item => /\.(mp4|mov|mkv|webm)$/i.test(item?.filename || "")));
    }
    return result;
}
export function directorResultKey(record) {
    if (record?.external_take_id) return 'external:' + record.external_take_id;
    if (record?.prompt_id) return record.prompt_id;
    const media = directorOutputVideos(record)[0];
    return media ? 'legacy:' + JSON.stringify([record.shot_id, media.type || 'output', (media.subfolder || '').replaceAll('\\', '/'), media.filename]) : null;
}
export function mergeDirectorResults(previous, incoming) {
    const records = new Map();
    for (const item of [...previous, ...incoming]) {
        const key = directorResultKey(item);
        if (!key) continue;
        const old = records.get(key);
        // A delayed pending index must not replace a completed result.
        if (old?.state === 'success' && directorOutputVideos(old).length && !directorOutputVideos(item).length && !item.integrity_error) continue;
        records.set(key, {...old, ...item});
    }
    return [...records.values()].sort((a,b) => (Number(b.submitted_at) || 0) - (Number(a.submitted_at) || 0));
}
export const isLowPreview = record => record?.preview_only === true ||
    String(record?.recipe || '').endsWith('_low_preview');
export function selectDirectorResult(records, selectedId = null) {
    if (selectedId) return records.find(item => directorResultKey(item) === selectedId);
    return records.find(item => !isLowPreview(item) && item.state === 'success' && directorOutputVideos(item).length) || records[0];
}
export function directorTaskLabel(state) {
    return {not_submitted:'待生成',pending:'已提交',queued:'排队中',running:'生成中',success:'已完成',error:'失败',cancelled:'已取消',unknown:'状态待核对',needs_review:'回执或媒体需核对',invalid:'输出需核对',missing:'文件缺失',corrupt:'文件损坏'}[state] || '状态待核对';
}
// Access to the storage property itself can throw (privacy modes / sandboxed frames).
const storageRead = (kind, key) => { try { return globalThis[kind].getItem(key); } catch { return null; } };
const storageWrite = (kind, key, value) => { try { globalThis[kind].setItem(key, value); return true; } catch { return false; } };
const storageRemove = (kind, key) => { try { globalThis[kind].removeItem(key); } catch { /* Optional recovery cache. */ } };
const clearAdoption = doc => { for (const shot of doc.shots) { delete shot.adoptedResultId; delete shot.filmTrim; } };
const stableJSON = value => JSON.stringify(value, function(_key, item) { return item && typeof item === 'object' && !Array.isArray(item) ? Object.fromEntries(Object.keys(item).sort().map(key=>[key,item[key]])) : item; });
function batchAttemptCursor(batchId, status, row) {
    if (status.attempt_protocol === undefined) return undefined; // Legacy Core.
    const cursor = status.next_cursor, index = status.next_index;
    const expected = {batch_id:batchId, project_id:status.project_id, index,
        shot_id:row.shot_id, request_id:row.request_id, attempt:row.attempt};
    if (status.attempt_protocol !== 1 || !Number.isSafeInteger(index) || index < 0 ||
        !Number.isSafeInteger(row.attempt) || row.attempt < 0 ||
        ![expected.shot_id, expected.request_id, expected.project_id].every(id => typeof id === 'string' && id) ||
        !cursor || stableJSON(cursor) !== stableJSON(expected)) throw Error('当前批次尝试身份无法核对，未提交任务。');
    return cursor;
}
export function directorShotInputKey(doc, shot, assets = []) {
    const sampling = shot.samplingInherit === false ? shot.sampling : doc.sampling;
    const mode = sampling?.mode || 'single';
    const activeSampling = Object.fromEntries(Object.entries(sampling || {mode:'single'}).filter(([key])=>!['single','two_pass','hyperflow'].includes(key)));
    if(mode==='hyperflow' && sampling.variant==='single8')delete activeSampling.high_loras;
    if(mode==='hyperflow' && sampling.variant==='continuous4plus4separate' && sampling.stage_checkpoint?.mode==='resume_tail'){
        delete activeSampling.low_loras;
        for(const key of ['stage_relay','stage_eav'])if(activeSampling[key]){
            activeSampling[key]={...activeSampling[key]};delete activeSampling[key].head;
        }
    }
    const generation = {...doc.generation};
    if(mode!=='single')for(const key of ['resolution_mp','lora','loras','lora_mode','lora_strength'])delete generation[key];
    else if(sampling){
        if(sampling.resolution_mp!=null)delete generation.resolution_mp;
        if(sampling.loras!=null)for(const key of ['lora','loras','lora_mode','lora_strength'])delete generation[key];
    }
    // Row IDs/source labels and disabled drafts are editing metadata, not sampling inputs.
    for(const holder of [activeSampling,generation])for(const key of ['loras','low_loras','high_loras']){
        if(Array.isArray(holder[key]))holder[key]=holder[key].filter(row=>row.enabled!==false).map(row=>{
            const input={name:row.name,strength:row.strength??1};
            for(const [field,legacy] of [['file_alpha_policy','legacy_tensor_only'],['prefix_policy','legacy']])
                if(row[field]!==undefined&&row[field]!==legacy)input[field]=row[field];
            for(const [field,legacy] of [['start_percent',0],['end_percent',1]])
                if(row[field]!==undefined&&row[field]!==legacy)input[field]=row[field];
            return input;
        });
    }
    if(activeSampling.lora_mode==='none')activeSampling.loras=[];
    if(generation.lora_mode==='none')generation.loras=[];
    const controlMode=controlSamplingMode(doc,shot);
    const ids = [...new Set([...(doc.sharedRefs || []),...(shot.tray || []),shot.first,shot.last,...(shot.refs || []),shot.audio,...middleAssetIds(shot,true),...(shot.castBindings||[]).flatMap(c=>[c.face,c.wardrobe,c.prop,c.voice]),...controlAssetIds(shot,true,controlMode)].filter(Boolean))];
    const media = new Map(assets.map(item=>[item.id,item]));
    const value = {
        global:doc.global || '', sharedRefs:doc.sharedRefs || [], mode:shot.mode, sound:shot.sound,
        first:shot.mode==='first'||shot.mode==='ends'?shot.first:null,last:shot.mode==='ends'?shot.last:null,
        refs:shot.mode==='text'?[]:shot.refs || [],tray:shot.tray || [],
        audio:shot.sound==='native'?null:{id:shot.audio,start:shot.start,end:shot.end},
        writingMode:shot.writingMode || 'simple',
        prompt:shot.writingMode==='advanced'?shot.prompt || '':shot.simplePrompt || '',
        events:shot.writingMode==='advanced'?(shot.events || []).map(({start,end,text})=>({start,end,text})):[],
        duration:shot.duration,manualDuration:shot.manualDuration,autoDuration:shot.autoDuration,
        ratio:doc.sharedRatio?doc.ratio:shot.ownRatio || shot.ratio,
        seed:directorSeed(shot), sampling:activeSampling,generation,
        d3:shot.d3Inherit===false?shot.d3:doc.d3 || shot.d3,
        assets:ids.map(id=>{const a=media.get(id)||{};return {id,sha256:a.sha256,kind:a.kind,width:a.width,height:a.height,duration:a.duration,has_audio:a.has_audio};}),
    };
    if(shot.castBindings?.length)value.castBindings=shot.castBindings;
    const scopeRules = doc.referenceScope || [];
    if (scopeRules.length) {
        value.referenceScope = scopeRules;
        if (scopeRules.some(row=>row.ranges)) value.referenceScopeClock = doc.shots.map(s=>({
            id:s.id, manualDuration:s.manualDuration, autoDuration:s.autoDuration, writingMode:s.writingMode,
            eventEnds:(s.events || []).map(e=>e.end),sound:s.sound,audio:s.audio,start:s.start,end:s.end,
        }));
    }
    const candidate = radarCandidateInputState(doc, shot, assets);
    const middle = middleInputState(shot);
    if (middle !== undefined) value.middleKeyframes = middle;
    const controls=controlInputState(shot,controlMode);
    if(controls!==undefined)value.controlRegions=controls;
    if (candidate !== undefined) value.radarCandidate = candidate;
    const sorted=v=>Array.isArray(v)?v.map(sorted):v&&typeof v==='object'?Object.fromEntries(Object.keys(v).sort().map(key=>[key,sorted(v[key])])):v;
    return JSON.stringify(sorted(value));
}
export function moveDirectorShot(shots, id, target) {
    const from=shots.findIndex(shot=>shot.id===id);
    if(from<0||!Number.isInteger(target)||target<0||target>=shots.length||from===target)return shots;
    const next=[...shots];next.splice(target,0,next.splice(from,1)[0]);return next;
}
export function makeDirectorServices(ctx) {
    const { $, esc, notify, showDialog } = ctx;
    // The HTML prototype is intentionally kept as the stable D1 layout.  At
    // runtime the real service owns the badge/copy so users cannot mistake the
    // current D2a–D2c queue bridge for the old preflight-only page.
    const badge = $(".o-badge");
    if (badge) badge.textContent = "D2a–D2c · 真实生成";
    const note = $(".o-note");
    if (note) note.textContent = "D2a–D2c：文字、首帧、首尾、参考素材、原音驱动和参考音色均按正式 Core 配方编译；GPU画质仍需逐项验收。";
    const generationButton = $("[data-action=\"generate\"]");
    if (generationButton) {
        const normalizeLabel = () => {
            if (/编译预检|生成第/.test(generationButton.textContent || "")) {
                generationButton.textContent = "生成当前镜头";
            }
        };
        new MutationObserver(normalizeLabel).observe(generationButton, { childList: true, characterData: true, subtree: true });
        normalizeLabel();
    }
    const base = directorServiceBase(import.meta.url);
    const id = directorUUID;
    const onlineNote = "D2a–D2c：文字、首帧、首尾、参考素材、原音驱动和参考音色均按正式 Core 配方编译；GPU画质仍需逐项验收。";
    // A session copy is a last resort, never presented as durable local storage.
    const recoveryRead = key => storageRead('sessionStorage', key) ?? storageRead('localStorage', key);
    function recoveryWrite(key, raw) {
        if (storageWrite('localStorage', key, raw)) {
            storageRemove('sessionStorage', key);
            return true;
        }
        storageWrite('sessionStorage', key, raw);
        return false;
    }
    let unsafeDraft = false, unsafeEditor = false, draftTimer = null, lastTypedWrite = -Infinity;
    const warning = $('[data-recovery-warning]');
    function markProtection(failed) {
        unsafeDraft = failed;
        if (warning) warning.hidden = !failed;
        reportActivity();
    }
    function reportActivity() {
        if (window.parent && window.parent !== window) parent.postMessage({
            type:'t8-director:activity', batch:!!activeBatch, busy:!!busy, unsafe:unsafeDraft || unsafeEditor,
            pausing:!!activeBatch && pauseBatch, progress:activeBatch ? $('[data-batch-progress]')?.textContent : '',
        }, location.origin);
    }
    let tab = storageRead('sessionStorage', 't8director.tab') || id();
    storageWrite('sessionStorage', 't8director.tab', tab);
    let draftKey = "t8director.draft:" + tab;
    // Part of the saved envelope, including the snapshot used by external-take registration.
    let directorSaveId;
    let projectId = id(), revision = 0, title = "我的第一部短片", busy = false, saving = false, reconnectId = null;
    let projectEpoch = 0;
    let resultRequest = 0, compileRequest = 0, d3Request = 0, projectLoadRequest = 0, editEpoch = 0;
    let reconnectTarget = null, lastJobDialog = null;
    let leaving=false, batchLabel='';
    let activeBatch = null, pauseBatch = false, versionRequest = 0, tasksRequest = 0, versionCopy = null, configurationRequest = 0;
    let externalTakeDialog = null, conversionVersionDialog = null;
    const completedResults = new Map();
    const contextToken = () => `${projectId}:${projectEpoch}`;
    let latest = null, latestSnapshot = null, importFile = null, activeJobId = null, activeUpload = null, stopWatchingJob = null;
    let activeJobKey = "t8director.activeJob:" + tab;
    let scopeFallbackDraft = null, scopeFallbackEditor = null, releaseScope = null, scopeClaimed = false;
    const pendingRequests = new Map();
    let pendingRequestReview = null;
    let pendingProjectSwitch = null;
    $("[data-dialog]").addEventListener('close',()=>{if(!$("[data-dialog]").open){pendingProjectSwitch=null;externalTakeDialog=null;}});
    // sessionStorage is copied by window.open. Hold an exclusive same-origin
    // lock for this document so a second live document cannot share its draft.
    async function claimScope(recoverCurrent = false) {
        const oldTab = tab;
        const recovery = recoverCurrent ? JSON.stringify(envelope()) : recoveryRead(draftKey);
        const job = storageRead('sessionStorage', activeJobKey);
        const editorDrafts = scopeFallbackEditor ?? recoveryRead('t8director.editors:' + oldTab);
        const handoff = storageRead('sessionStorage', 't8director.handoff');
        storageRemove('sessionStorage', 't8director.handoff');
        // A duplicate tab inherits sessionStorage, but not a pagehide handoff.
        const isolated = () => !recoverCurrent && handoff === oldTab ? oldTab : id();
        const locks = window.navigator?.locks;
        if (locks?.request) {
            const acquire = candidate => new Promise((resolve, reject) => {
                locks.request('t8director.tab:' + candidate, {ifAvailable:true}, async lock => {
                    if (!lock) { resolve(false); return; }
                    await new Promise(release => { releaseScope = release; resolve(true); });
                }).catch(reject);
            });
            try { while (!await acquire(tab)) tab = id(); }
            catch { tab = isolated(); }
        } else if (window.navigator) tab = isolated();
        draftKey = 't8director.draft:' + tab;
        activeJobKey = 't8director.activeJob:' + tab;
        if (tab !== oldTab) {
            if (recovery) { scopeFallbackDraft = recovery; recoveryWrite(draftKey, recovery); }
            if (job) storageWrite('sessionStorage', activeJobKey, job);
            if (editorDrafts) {
                const editorKey = 't8director.editors:' + tab;
                recoveryWrite(editorKey, editorDrafts);
                scopeFallbackEditor = recoveryRead(editorKey) === editorDrafts ? null : editorDrafts;
            }
            // Never replace the recovery pointer with an empty namespace.
            if ((!recovery || recoveryRead(draftKey) === recovery) && !scopeFallbackEditor)
                storageWrite('sessionStorage', 't8director.tab', tab);
        }
        scopeClaimed = true;
    }
    ctx.root.inert = true;
    const scopeReady = claimScope();
    $('[data-recovery-export]')?.addEventListener?.('click', () => download("director.project.json", envelope()));
    window.addEventListener('beforeunload', event => {
        flushDraft();
        if (unsafeDraft || unsafeEditor) { event.preventDefault(); event.returnValue = ''; }
    });
    document.addEventListener?.('visibilitychange', () => { if (document.hidden) flushDraft(); });
    function leaveDirector() {
        flushDraft();
        leaving = pauseBatch = true;
        stopWatchingJob?.('detached'); // The server owns the current task; keep its recovery ID.
    }
    window.addEventListener('t8-director:leaving', leaveDirector);
    window.addEventListener('t8-director:check-leave', event => {
        flushDraft();
        if (unsafeDraft || unsafeEditor) event.preventDefault();
    });
    window.addEventListener('t8-director:pause', pauseAfterShot);
    window.addEventListener('pagehide', event => {
        if (!event.persisted) leaveDirector(); else pauseBatch=true;
        flushDraft();
        if (!event.persisted && scopeClaimed && storageRead('sessionStorage','t8director.tab') === tab)
            storageWrite('sessionStorage','t8director.handoff',tab);
        releaseScope?.(); releaseScope = null;
    });
    window.addEventListener('pageshow', event => {
        if (!event.persisted) return;
        ctx.root.inert = true;
        claimScope(true).then(()=>draft()).finally(()=>{ctx.root.inert=false;});
    });
    const batchKey = owner => "t8director.batch:" + owner;
    const savedBatchId = owner => { try { return localStorage.getItem(batchKey(owner)); } catch { return null; } };
    const saveBatchId = (owner, batchId) => { try { localStorage.setItem(batchKey(owner), batchId); } catch { notify("浏览器无法记住批次链接；请保存此批次 ID：" + batchId); } };
    const assetURL = aid => new URL("assets/" + aid, base).href;
    const connectionNotice = () => {
        const online = navigator.onLine !== false;
        const badge = $(".o-badge");
        if (badge && !activeJobId) badge.textContent = online ? "D2a–D2c · 真实生成" : "离线 · 草稿仍保留";
        const note = $(".o-note");
        if (note) note.textContent = online ? onlineNote : "当前浏览器离线：保存／上传／生成需恢复连接后手动重试，不会自动补交；请确认草稿保护状态，必要时导出备份。";
    };
    window.addEventListener("online", connectionNotice);
    window.addEventListener("offline", connectionNotice);
    connectionNotice();
    function uploadNotice(message, cancellable = false) {
        notify(message);
        const notice = $("[data-notice]");
        if (!notice) return;
        notice.querySelector("[data-upload-cancel]")?.remove();
        if (!cancellable) return;
        const button = document.createElement("button");
        button.type = "button";
        button.dataset.service = "cancel-upload";
        button.dataset.uploadCancel = "";
        button.textContent = "取消上传";
        button.title = "取消网络上传；未确认的素材不会加入本镜";
        notice.append(" ", button);
    }
    function rememberJob(promptId, recipe, shotId, owner) {
        try { sessionStorage.setItem(activeJobKey, JSON.stringify({ prompt_id: promptId, recipe: recipe || "director", project_id: owner, shot_id: shotId, started_at: Date.now() })); }
        catch { /* Storage can be disabled; in-memory polling still remains safe. */ }
    }
    function pendingJob() {
        try {
            const value = JSON.parse(sessionStorage.getItem(activeJobKey) || "null");
            return value && typeof value.prompt_id === "string" ? value : null;
        } catch { return null; }
    }
    function showJobDialog(promptId, heading, body, force = false) {
        const dialog = $("[data-dialog]");
        // Background task updates must not replace an editor, library or confirmation.
        if (!force && (otherModalOpen() || (dialog.open && !dialog.dataset.jobId))) return;
        showDialog(heading, body);
        dialog.dataset.jobId = promptId;
    }
    function otherModalOpen() {
        return [...(ctx.root.querySelectorAll?.('dialog[open]') || [])].some(dialog=>dialog!==$('[data-dialog]'));
    }
    function showActiveJob(force = true) {
        if (!activeJobId) {
            if (lastJobDialog) showJobDialog(...lastJobDialog, force);
            return;
        }
        const owner = pendingJob()?.project_id;
        showJobDialog(activeJobId, "导演台任务进行中", `<p>任务 ID：${esc(activeJobId)}</p><p>所属项目：${esc(owner || "旧记录未标注")}${owner && owner !== projectId ? "（不是当前项目）" : ""}</p><p data-job-state>正在跟踪原任务，不会重复提交。</p><button data-service="cancel-job">取消此任务</button>`, force);
    }
    function forgetJob(promptId = activeJobId) {
        try {
            const value = pendingJob();
            if (!promptId || !value || value.prompt_id === promptId) sessionStorage.removeItem(activeJobKey);
        } catch { /* Best effort only; the Core prompt remains the source of truth. */ }
    }
    const materialize = a => ({ ...a, url: assetURL(a.id), file: { arrayBuffer: async () => {
        const response = await fetch(assetURL(a.id));
        if (!response.ok) throw Error("服务端素材缺失，请重新上传并重连");
        return response.arrayBuffer();
    } } });
    const envelope = (selectedCurrent = ctx.current()) => {
        const aliasMaps = {};
        for (const s of ctx.doc().shots) aliasMaps[s.id] = Object.fromEntries([...ctx.tokenMap(s)].map(([aid, alias]) => [alias, aid]));
        return { schema: "t8.minimax_h3.director_project", version: 2, id: projectId, revision, title,
            ...(directorSaveId ? {directorSaveId} : {}),
            doc: structuredClone(ctx.doc()), current: selectedCurrent, aliasMaps,
            assets: [...ctx.assets().values()].map(a => Object.fromEntries(Object.entries(a).filter(([key]) => !["url", "file", "peaks", "missing"].includes(key)))) };
    };
    async function request(path, body, method = body ? "POST" : "GET", signal, metrics) {
        const readOnly = method === "GET" || path.startsWith("results/");
        const projectWrite = method === "POST" && path.startsWith("projects/") && !!body?.project;
        const bounded = window.setTimeout && (projectWrite || (readOnly && /^(?:jobs|projects|results|batches|models)(?:\/|$)/.test(path)));
        const controller = bounded ? new AbortController() : null;
        const abort = () => controller.abort();
        let expired = false, timer;
        if (bounded) {
            if (signal?.aborted) abort();
            else signal?.addEventListener('abort', abort, {once:true});
            timer = window.setTimeout(() => { expired = true; abort(); }, projectWrite ? 30000 : 15000);
        }
        try {
            const response = await fetch(new URL(path, base), { method, credentials: "same-origin", signal:controller?.signal || signal,
                ...(body ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}) });
            let data;
            try { data = await response.json(); }
            catch (error) {
                if (error.name === 'AbortError') throw error;
                const failure = Error("服务端未返回有效 JSON（HTTP " + response.status + "），请检查 Core 或代理。");
                failure.status=response.status; throw failure;
            }
            if (!response.ok) { const e = Error(data?.error || "服务端请求失败（HTTP " + response.status + "）"); e.status = response.status; e.data = data; throw e; }
            if (metrics) metrics.header = response.headers?.get?.("Server-Timing") || "";
            return data;
        } catch (error) {
            if (expired && projectWrite) throw Error("保存等待超时，尚不确定是否已写入。请重试同一保存操作以核对版本；没有自动重试。");
            if (expired) throw Error("读取超时，请检查连接后重试；没有重新提交任务。");
            throw error;
        } finally {
            if (bounded) { window.clearTimeout(timer); signal?.removeEventListener('abort', abort); }
        }
    }
    const boardPath=id=>'reference-boards/'+encodeURIComponent(id);
    const referenceBoards={
        inspect:(project,id,signal)=>request(boardPath(id),{project},'POST',signal),
        original:(id,sha)=>new URL(boardPath('original')+'/'+encodeURIComponent(id)+'/'+encodeURIComponent(sha),base).href,
        async sheet(project,id,page,signal){
            const response=await fetch(new URL(boardPath(id),base),{method:'POST',credentials:'same-origin',
                headers:{'Content-Type':'application/json'},body:JSON.stringify({project,page}),signal});
            if(!response.ok)throw Error((await response.json()).error||'参考板导出失败');
            if(response.headers.get('Content-Type')!=='image/png')throw Error('参考板未返回 PNG');
            return response.blob();
        },
    };
    function readResults(owner, signal) {
        // Keep all IDs together: legacy eight-character prefixes must be unique
        // across the entire project, not just across a page of results.
        const ids = ctx.doc().shots.map(shot=>shot.id);
        const path = "results/" + encodeURIComponent(owner);
        const query = new URLSearchParams(ids.map(id=>['shot',id])).toString();
        const target = path + (query ? "?" + query : "");
        if (new URL(target, base).href.length > 6000 || ids.length > 200)
            return request(path,{shot_ids:ids},'POST',signal);
        return request(target,undefined,'GET',signal);
    }
    async function loadResults(owner = projectId, autoOpen = false) {
        const epoch = projectEpoch, sequence = ++resultRequest;
        const data = await readResults(owner);
        if (owner === projectId && epoch === projectEpoch && sequence === resultRequest) {
            // A lagging server index cannot erase a completion already observed here.
            for (const item of data.results || []) {
                if (completedResults.get(item.shot_id)?.prompt_id === item.prompt_id && directorOutputVideos(item).length) completedResults.delete(item.shot_id);
            }
            const observed = [...completedResults.values()];
            ctx.setResults(mergeDirectorResults(observed, data.results || []), autoOpen);
        }
        return data.results || [];
    }
    function flushDraft() { if (draftTimer !== null) draft(); }
    function scheduleDraft() {
        latest = null;
        if (!window.setTimeout || !window.clearTimeout || !scopeClaimed) return draft();
        // Protect the first change immediately. Throttle, don't debounce: a
        // continuous typing session must not starve the recovery snapshot.
        const write = () => { lastTypedWrite = performance.now(); draft(); };
        const wait = 100 - (performance.now() - lastTypedWrite);
        if (wait <= 0) write();
        else if (draftTimer === null) draftTimer = window.setTimeout(write, wait);
    }
    function draft() {
        if (draftTimer !== null) { window.clearTimeout(draftTimer); draftTimer = null; }
        latest = null;
        const checked = $("[data-preflight-status]");
        if (checked) checked.textContent = "草稿或镜头已更改，请重新检查；下方是旧检查记录。";
        const cached = scopeClaimed && recoveryWrite(draftKey, JSON.stringify(envelope()));
        if (scopeClaimed && !scopeFallbackEditor && (cached || storageRead('sessionStorage',draftKey) !== null))
            storageWrite('sessionStorage','t8director.tab',tab);
        markProtection(!cached);
        $("[data-save]").textContent = cached ? `本标签草稿已恢复保护 · 服务端版本 ${revision} · 请保存项目` : "浏览器草稿保存失败：可先导出 project.json，再重试服务端保存";
        return !!cached;
    }
    function syncProjectURL() {
        const url = new URL(location.href);
        url.searchParams.set("project_id", projectId);
        window.history.replaceState(window.history.state, "", url.href);
    }
    function beginProjectLoad() {
        return { sequence: ++projectLoadRequest, context: contextToken(), snapshot: JSON.stringify(envelope()), edits: editEpoch };
    }
    function acceptProjectLoad(ticket) {
        if (ticket.sequence !== projectLoadRequest || ticket.context !== contextToken()) return false;
        if (ticket.edits !== editEpoch || ticket.snapshot !== JSON.stringify(envelope())) {
            notify("载入期间有新编辑，已保留当前草稿；请保存后重新打开或导入项目。");
            return false;
        }
        return true;
    }
    function editorRecovery(key, value) {
        const storageKey = 't8director.editors:' + tab;
        let entries; try { entries = JSON.parse(scopeFallbackEditor ?? recoveryRead(storageKey) ?? '{}'); } catch { entries = {}; }
        if (!entries || typeof entries !== 'object' || Array.isArray(entries)) entries = {};
        const scopedKey = projectId + ':' + key;
        if (value === undefined) {
            const saved=entries[scopedKey];
            return saved && typeof saved.text==='string' && Array.isArray(saved.shared) &&
                Array.isArray(saved.tokens) && saved.tokens.every(pair=>Array.isArray(pair)&&pair.length===2&&pair.every(v=>typeof v==='string')) ? saved : null;
        }
        if (value === null) delete entries[scopedKey]; else entries[scopedKey] = value;
        if (!Object.keys(entries).length) {
            storageRemove('localStorage',storageKey); storageRemove('sessionStorage',storageKey);
            scopeFallbackEditor=null;return true;
        }
        const raw=JSON.stringify(entries), cached=recoveryWrite(storageKey,raw);
        scopeFallbackEditor=recoveryRead(storageKey)===raw?null:raw;
        return cached;
    }
    function switchProject(p, ticket, note = '') {
        if (!acceptProjectLoad(ticket)) return;
        if (!storageWrite('localStorage', draftKey + ':backup:' + projectId, ticket.snapshot)) {
            pendingProjectSwitch = {p, ticket, note, exported:false};
            showBackupRecovery();
            return;
        }
        finishProjectSwitch(p, note);
    }
    function showBackupRecovery() {
        const pending = pendingProjectSwitch;
        showDialog('浏览器无法备份当前草稿', '<p>浏览器存储已满或不可用，当前工程没有被替换。请先导出当前草稿，并确认文件已保存，再继续载入。</p>' +
            '<button data-service="backup-export">导出当前草稿备份</button> ' +
            `<button data-service="backup-continue" ${pending?.exported ? '' : 'disabled'}>已确认备份，继续载入</button> <button data-action="close">取消</button>`);
    }
    function finishProjectSwitch(p, note) {
        pendingProjectSwitch = null;
        hydrate(p); $("[data-dialog]").close(); draft();
        if (note) notify(note);
    }
    async function loadProject(owner, signal) {
        const project = await request("projects/" + encodeURIComponent(owner),undefined,'GET',signal);
        if (project?.id !== owner) throw Error("读取的项目与所选项目不一致，未替换当前草稿。");
        return project;
    }
    function hydrate(p) {
        if (p.schema !== "t8.minimax_h3.director_project" || ![0, 1, 2].includes(p.version) || !Array.isArray(p.doc?.shots) || !p.doc.shots.length) throw Error("不是支持的导演台项目，保留原文件");
        // Match the server's v0 defaults; prepare the entire replacement before
        // changing ownership, clearing results or invalidating pending requests.
        if (p.version === 0) p = {title:"我的短片", assets:[], revision:0, ...p};
        if (typeof p.id !== "string" || !p.id || typeof p.title !== "string" ||
            !Number.isSafeInteger(p.revision) || p.revision < 0 || !Array.isArray(p.assets))
            throw Error("项目身份、版本或素材清单无效，保留当前草稿。");
        const shots = new Set(p.doc.shots.map(s=>s?.id));
        if (shots.size !== p.doc.shots.length || !shots.has(p.current) ||
            [...shots].some(key=>typeof key !== "string" || !key))
            throw Error("项目镜头 ID 重复或当前镜头不存在，保留当前草稿。");
        const assets = new Map();
        for (const a of p.assets) {
            if (typeof a?.id !== "string" || !a.id || assets.has(a.id)) throw Error("素材 ID 缺失或重复，保留当前草稿。");
            assets.set(a.id, materialize(a));
        }
        p.doc.shots.forEach(validateMiddleDraft);
        validateControlProject(p);
        // Never use client-supplied URLs, filesystem paths or executable code.
        const restored = structuredClone(p.doc);
        restored.sampling ??= { mode: "single" };
        projectEpoch++;
        completedResults.clear();
        if (draftTimer !== null) { window.clearTimeout(draftTimer); draftTimer = null; }
        lastTypedWrite = -Infinity;
        projectId = p.id; revision = p.revision; title = p.title;
        directorSaveId = typeof p.directorSaveId === "string" ? p.directorSaveId : undefined;
        ctx.replace(restored, p.current, assets);
        latest = null; ctx.resetHistory(); ctx.render();
        loadResults(projectId, true).catch(error => notify("镜头成片记录暂时无法读取：" + error.message));
        refreshBatchButton(projectId).catch(error => notify("批次读取失败；没有自动提交：" + error.message));
        $("[data-project-title]").value = title;
        $("[data-save]").textContent = `已载入项目 · 服务端版本 ${revision}`;
        storageWrite('localStorage', 't8director.lastProject', projectId);
        syncProjectURL();
    }
    function download(name, value) {
        downloadBytes(name, JSON.stringify(value, null, 2));
    }
    function downloadBytes(name, bytes) {
        const url = URL.createObjectURL(new Blob([bytes], { type: "application/json" }));
        const anchor = document.createElement("a"); anchor.href = url; anchor.download = name; anchor.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    // Store the attempt ID with the ordinary project (extra fields are round-tripped
    // by ProjectStore). The receipt has to match that write AND its user content;
    // equal revisions or equal text from another tab are not acknowledgements.
    function sameSavedContent(stored, sent) {
        const snapshot = p => [p.id,p.title,p.current,p.doc,p.aliasMaps||{},
            (p.assets||[]).map(a=>[a.id,a.kind,a.sha256,a.size])];
        return stored.revision === sent.revision + 1 && stored.directorSaveId === sent.directorSaveId &&
            stableJSON(snapshot(stored)) === stableJSON(snapshot(sent));
    }
    async function saveCurrent(project) {
        const key='t8director.save:'+tab+':'+project.id;
        let pending=pendingRequests.get(key);
        if (!pending) try { pending=JSON.parse(storageRead('sessionStorage',key)); } catch { /* Optional. */ }
        const forget=()=>{pendingRequests.delete(key);storageRemove('sessionStorage',key);};
        if (pending?.directorSaveId && pending.id===project.id && pending.revision===project.revision) {
            let remote;
            try { remote=await request('projects/'+encodeURIComponent(project.id)); }
            catch(error) { if (error.status!==404 || project.revision!==0) throw error; }
            if (remote && remote.revision!==project.revision) {
                if (!sameSavedContent(remote,pending))
                    throw Error('服务端版本与上次提交不一致，未覆盖。请先导出本地草稿，再打开项目对照或另存副本。');
                forget();
                return {saved:remote,confirmed:pending};
            }
        }
        const sent={...project,directorSaveId:id()};
        pendingRequests.set(key,sent);
        storageWrite('sessionStorage',key,JSON.stringify(sent));
        try {
            const saved=await request("projects/"+project.id,{project:sent,expected_revision:project.revision});
            if (saved?.revision===project.revision+1 && (saved.id===undefined || saved.id===project.id)) forget();
            return {saved,confirmed:sent};
        } catch (error) {
            if ([400,409,422].includes(error.status)) forget();
            throw error;
        }
    }
    function copySnapshot({directorSaveId: _attempt, ...draft}, copyId) {
        const p={...structuredClone(draft),id:copyId,revision:0,title:draft.title+' · 副本'};
        clearAdoption(p.doc);
        return p;
    }
    async function save(copy = false) {
        flushDraft();
        if (saving) { notify('项目正在保存，请等待本次确认；新编辑仍保留在草稿。'); return; }
        saving = true; $("[data-save]").textContent = "正在保存到服务端…";
        const epoch = projectEpoch;
        try {
            const before = envelope();
            const copyKey = 't8director.copy:' + before.id;
            let pendingCopy = null;
            try { pendingCopy = pendingRequests.get(copyKey) || JSON.parse(storageRead('sessionStorage', copyKey) || 'null'); } catch { /* Corrupt optional cache. */ }
            const p = copy ? (pendingCopy?.project && !pendingCopy.rejected ? pendingCopy.project : copySnapshot(before,pendingCopy?.project?.id || id())) : before;
            let backupOK = true;
            if (copy) {
                // Backup is attempted BEFORE creating a server copy. A failed
                // optional backup must not turn a successful remote save into failure.
                backupOK = storageWrite('localStorage', draftKey + ':backup:' + before.id, JSON.stringify(before));
                pendingCopy = {project:p}; pendingRequests.set(copyKey,pendingCopy);
                storageWrite('sessionStorage', copyKey, JSON.stringify(pendingCopy));
            }
            let saved, confirmed=p;
            try {
                if(copy) saved = await request("projects/" + p.id, { project: p, expected_revision: p.revision });
                else ({saved,confirmed}=await saveCurrent(p));
            }
            catch (error) {
                if(copy && error.status===400){
                    pendingCopy={project:p,rejected:true};pendingRequests.set(copyKey,pendingCopy);
                    storageWrite('sessionStorage',copyKey,JSON.stringify(pendingCopy));
                }
                if (!copy || error.status !== 409) throw error;
                // A lost successful response is retried against the SAME target.
                // Never accept an unrelated/edited copy as this acknowledgement.
                const existing = await request('projects/' + p.id);
                if (existing.id !== p.id || existing.revision !== 1 || existing.title !== p.title || stableJSON(existing.doc) !== stableJSON(p.doc) || stableJSON(existing.aliasMaps || {}) !== stableJSON(p.aliasMaps || {}) || stableJSON((existing.assets || []).map(a=>a.id)) !== stableJSON(p.assets.map(a=>a.id))) {
                    throw Error('副本目标已存在或发生变化，请在“打开项目”核对：' + p.id + '。未另建副本，当前草稿保留。');
                }
                saved = existing;
            }
            // Legacy servers return just the next revision. Check ownership
            // whenever the server also echoes a project identity.
            if (saved?.revision !== p.revision + 1 || (saved.id !== undefined && saved.id !== p.id))
                throw Error("保存回执与项目或版本不符；请核对服务端版本，当前草稿保留。");
            const savedProject = { ...confirmed, revision: saved.revision };
            if (copy) { pendingRequests.delete(copyKey); storageRemove('sessionStorage',copyKey); }
            // A response belongs to the document that initiated it, never a subsequently opened project.
            if (epoch !== projectEpoch) {
                storageWrite('localStorage', draftKey + ':saved:' + p.id, JSON.stringify(savedProject));
                notify("先前项目已保存；当前打开的项目与草稿保持不变。");
                return;
            }
            // A new write ID is not an edit. Keep it on the acknowledged snapshot
            // so registration and other identity-bound actions see precisely what was saved.
            const expected = copy ? copySnapshot(before,p.id) : {...before,directorSaveId:confirmed.directorSaveId};
            const changed = stableJSON(expected)!==stableJSON(confirmed) || JSON.stringify(envelope()) !== JSON.stringify(before);
            if (copy) {
                backupOK = storageWrite('localStorage', draftKey + ':backup:' + before.id, JSON.stringify(envelope())) && backupOK;
                projectEpoch++;
                projectId = p.id;
                clearAdoption(ctx.doc());
                completedResults.clear(); ctx.clearResults?.(); ctx.resetHistory();
                // p may be an earlier attempt whose reply was lost. Keep a
                // title edited before retry just as we keep edits during POST.
                if (title === before.title && expected.title === p.title) title = p.title;
                $("[data-project-title]").value = title;
            }
            revision = saved.revision;
            directorSaveId = savedProject.directorSaveId;
            // Keep edits made while the request was in flight, with the new CAS revision.
            const draftOK = draft();
            if (!changed && !draftOK) markProtection(false); // This exact snapshot is now on the server.
            syncProjectURL();
            const lastOK = storageWrite('localStorage', 't8director.lastProject', projectId);
            $("[data-save]").textContent = changed ? `已保存请求时的版本 ${revision} · 后续编辑已保留在草稿，请再次保存` : `已真实保存到服务端 · 版本 ${revision}`;
            const recoveryWarning = !draftOK || !lastOK || !backupOK ? ' 服务端已保存，但本地恢复保护不完整；请导出当前草稿并保留项目链接。' : '';
            $("[data-save]").textContent += recoveryWarning;
            notify((copy ? '已另存编辑副本，不继承原工程的成片采用和裁剪；携带成片请使用工程 ZIP。' : '') + (changed ? "保存期间的新编辑已保留，尚未提交到服务端；可继续编辑或再次保存。" : "项目与服务端素材身份已保存；没有提交生成。") + recoveryWarning);
            parent.postMessage({ type: "t8-director:saved", project: savedProject }, location.origin);
            if(copy){ctx.render();loadResults(projectId).catch(error=>notify('副本成片记录读取失败：'+error.message));refreshBatchButton().catch(()=>{});}
        } catch (e) {
            if (epoch === projectEpoch) $("[data-save]").textContent = "保存未完成 · 草稿保留 · 可重试／另存副本";
            notify(e.message); // A conflict never auto-merges or replaces either draft.
        } finally { saving = false; }
    }
    async function upload(file) {
        if (!file) throw Error("没有选择素材");
        if (navigator.onLine === false) throw Error("当前离线，素材不会提交；请恢复连接后重试，草稿仍保留");
        if (Number.isFinite(file.size) && file.size > 1024 * 1024 * 1024) {
            throw Error("单素材超过1GiB，未上传；请分段或压缩后重试");
        }
        const form = new FormData(); form.append("file", file);
        uploadNotice("正在上传 " + file.name + "（0%），成功确认后才加入本镜；失败可重试。", true);
        // Fetch does not expose upload progress in browsers.  XHR is used only
        // for this one POST so a 1 GiB boundary is visible to a beginner and a
        // disconnect never leaves a half-registered asset in the project.
        const data = await new Promise((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            activeUpload = xhr;
            xhr.open("POST", new URL("assets", base), true);
            xhr.withCredentials = true;
            xhr.upload.onprogress = event => {
                if (!event.lengthComputable) return;
                uploadNotice("正在上传 " + file.name + "（" + Math.round(event.loaded / event.total * 100) + "%），成功确认后才加入本镜；失败可重试。", true);
            };
            xhr.onerror = () => reject(Error("素材上传中断，服务端未确认注册；请保持草稿并重试"));
            xhr.ontimeout = () => reject(Error("素材上传超时，服务端未确认注册；请保持草稿并重试"));
            xhr.onabort = () => reject(Error("已取消素材上传；服务端未确认注册，草稿与原素材不受影响"));
            xhr.onload = async () => {
                let value = {};
                try { value = JSON.parse(xhr.responseText || "{}"); } catch { reject(Error("素材上传返回无法读取，请重试")); return; }
                if (xhr.status < 200 || xhr.status >= 300) { reject(Error(value.error || "素材上传失败，请重试")); return; }
                resolve(value);
            };
            xhr.onloadend = () => { if (activeUpload === xhr) activeUpload = null; };
            xhr.send(form);
        });
        uploadNotice("素材已由服务端确认注册。", false);
        return materialize(data);
    }
    async function compile() {
        const p = envelope();
        const epoch = projectEpoch, sequence = ++compileRequest, snapshot = JSON.stringify(p);
        const result = await request("compile", { project: p, shot_id: p.current });
        // Changing project, shot or draft invalidates this preview, not the new context.
        if (epoch !== projectEpoch || sequence !== compileRequest || snapshot !== JSON.stringify(envelope())) return result;
        assertMiddleProtocol(p,result,[p.current]);
        assertControlProtocol(p,result,[p.current]);assertCast(p,result,[p.current]);
        const shot = result.shots?.find(s => s.id === p.current);
        if (!shot?.canvas) throw Error("预检响应缺少请求镜头的画布信息，请重试。");
        latest = result;
        latestSnapshot = snapshot;
        ctx.refreshSummary?.();
        if(otherModalOpen()){notify('当前镜头预检已返回；请关闭当前窗口后查看，不打断编辑或审片。');return latest;}
        const inputs = shot.canvas.preprocessing.filter(p => p.state === "cpu_processed").map(p => `<figure><img style="max-height:300px;width:100%;object-fit:contain" src="${new URL(`assets/${p.asset_id}/input-preview?width=${shot.canvas.width}&height=${shot.canvas.height}`, base)}" alt="实际CPU首尾输入"><figcaption>实际首尾输入 ${shot.canvas.width}×${shot.canvas.height} · 等比缩放${p.padding_needed ? "＋黑边填充" : ""}，不拉伸、不裁人物</figcaption></figure>`).join("");
        const issues = (latest.errors || []).map((issue,index) => `<li>${esc(issue.message)} <button data-service="locate-issue" data-issue-index="${index}">去修正</button></li>`).join("");
        const warnings = (latest.warnings || []).map(issue => `<li>${esc(issue.message)}</li>`).join("");
        const geometry = Number.isInteger(shot.canvas.width) && Number.isInteger(shot.canvas.height)
            ? `<p>预检尺寸：${shot.canvas.width} × ${shot.canvas.height} · ${(shot.canvas.width * shot.canvas.height / 1000000).toFixed(3)} MP</p>` : "";
        const submission = shot.reference_submission;
        const roleNames = {first_frame:'首帧',last_frame:'尾帧',middle_keyframe:'中间关键帧',
            ref_image:'参考图',ref_video:'参考视频',ref_video_audio:'参考视频的声音',drive_audio:'驱动音轨',ref_audio:'参考音频'};
        const currentInputs = submission ? `<details open data-reference-submission><summary>本镜送模素材与提示词</summary>
            <p>按本镜的实际编号显示，和素材库全局顺序可能不同。这里是编译预览，尚未运行模型。</p>
            ${submission.slots.length ? `<ol>${submission.slots.map(slot=>`<li><strong>${esc(slot.native)}</strong> · ${esc(roleNames[slot.role] || slot.role)} · ${esc(slot.name || '缺失素材')} ${slot.input_sha256 ? `<small title="${esc(slot.input_sha256)}">输入 SHA ${esc(slot.input_sha256.slice(0,12))}</small>` : '<strong>未核对，不能视为已送模</strong>'}</li>`).join('')}</ol>` : '<p>本镜未引用素材。</p>'}
            ${submission.audio_selection ? `<p>声音选用区间：${esc(submission.audio_selection.start)}–${esc(submission.audio_selection.end)} 秒</p>` : ''}
            <pre style="white-space:pre-wrap">${esc(submission.prompt)}</pre>
            ${submission.content_sha256 ? `<small title="${esc(submission.content_sha256)}">本次素材与提示词身份 ${esc(submission.content_sha256.slice(0,12))}</small>` : ''}</details>` : "";
        const window = shot.reference_scope;
        const states = {active:'本镜生效',outside:'本镜不生效',partial:'只覆盖部分镜头，不能提交',
            clock_unavailable:'全片帧坐标待修复',voice_only:'仅旁白不送图',muted:'本镜停用参考伴音',selected_voice:'指定声线，保持使用'};
        const scopeInputs = window ? `<details open data-reference-scope-report><summary>参考生效范围</summary>
            <p>${window.window ? `全片帧 [${esc(window.window[0])}, ${esc(window.window[1])}) · 24fps` : '全片帧坐标暂不可计算'} · 不裁参考源。</p>
            <ul>${window.decisions.map(row=>`<li>${esc(ctx.assets().get(row.asset_id)?.name||row.asset_id)} · ${esc(roleNames[row.role]||row.role)} · ${esc(states[row.state]||row.state)}${row.effective_slot?` · ${esc(row.effective_slot)}`:''}</li>`).join('')}</ul>
            ${window.delivery_audio_asset_id ? '<p>交付原音仍单独使用所选录音，不受参考范围影响。</p>' : ''}
            <button data-service="reference-scope">修改生效范围</button></details>` : "";
        showDialog("当前镜头编译预检", `<p data-preflight-status role="status">${latest.ready ? "项目与素材检查通过" : "请先解决当前镜头的问题"} · 不代表依赖、GPU 或画质已验收。</p>${geometry}${issues ? `<ul class="w-preflight-issues">${issues}</ul>` : ""}${warnings ? `<details open><summary>提醒（不等于禁止生成）</summary><ul>${warnings}</ul></details>` : ""}${inputs}${scopeInputs}${castSummary(shot)}${currentInputs}<p>其他镜头的未完成草稿不会阻止当前镜头。</p><details><summary>技术详情与原始报告</summary><pre>${esc(JSON.stringify({ errors: latest.errors, warnings: latest.warnings, current_shot: shot, compilation_sha256: latest.compilation_sha256 }, null, 2))}</pre></details>`);
        notify(latest.ready ? "当前镜头预检通过，可生成这一镜。" : "当前镜头预检未通过，素材和草稿仍保留。");
        return latest;
    }
    function assertCast(p,report,ids){
        if(p.doc.shots.some(s=>ids.includes(s.id)&&s.castBindings?.length)&&report.extensions?.cast_v1!==1)
            throw Error('当前 Core 还不能读取角色绑定，请重启更新后的 Core 再试。');
    }
    const castFields={face:'人物脸',wardrobe:'服装',prop:'道具',voice:'声音'};
    function castSummary(shot){
        const cast=shot.cast;
        if(!cast?.cards?.length)return '';
        const cards=cast.cards.map(c=>{
            const assigned=Object.entries(c.slots).map(([k,r])=>esc(castFields[k])+'：'+
                esc(ctx.assets().get(r.asset_id)?.name||'未重连')+' · '+esc(r.state==='voice_only'?'旁白不送图':r.native.join(' / ')||'未生效')+
                (r.source==='shared'?'（共享）':'')).join('；');
            return `<li><b>${esc(c.name)}</b> · ${c.appearance==='voice_only'?'仅旁白':'出镜'}<br>${assigned||'未绑定素材'}</li>`;
        }).join('');
        const stacks=Object.entries(cast.lora_config).flatMap(([key,rows])=>rows.map(r=>
            (key==='low_loras'?'一采':key==='high_loras'?'二采':'单采')+' · '+r.name+' × '+r.strength+' ['+r.start+', '+r.end+']'));
        const anchors=cast.anchors.map(row=>({first_frame:'首帧',middle_keyframe:'中间帧',last_frame:'尾帧'})[row.role]+' '+row.native);
        return `<details open data-cast-summary><summary>本镜角色与实际输入</summary><ul>${cards}</ul>
            <p>画面锚点：${esc(anchors.join(' / ')||'无')}（不是剪点）</p>
            <p>${cast.lora_source==='shot'?'本镜设置':'继承全片'} · 内容 LoRA 作用于整镜，不隔离角色：${esc(stacks.join('；')||'未指定内容 LoRA')}</p></details>`;
    }
    function openCast(){
        const target=ctx.doc().shots.find(s=>s.id===ctx.current());
        const origin=contextToken(), initial=stableJSON(envelope()), dialog=$('[data-dialog]');
        showDialog('本镜角色 · '+target.name,`<p>选择角色用到的图片和声音。仅旁白会停用该角色的图，但不会改写文案、替换驱动录音或保证画面无人。声音作为参考，最终原声仍由声音设置决定。</p>
            <form data-cast-form><div data-cast-list></div><div class="o-row">
            <button type="button" data-cast-add>＋ 角色</button><button type="button" data-cast-preview>预览编号与提示词</button>
            <button type="submit">应用到本镜</button></div><div data-cast-note role="status"></div></form>`);
        const form=$('[data-cast-form]'), list=$('[data-cast-list]'), note=$('[data-cast-note]');
        let sequence=0;
        const current=()=>dialog.open&&form.isConnected&&contextToken()===origin&&initial===stableJSON(envelope())&&ctx.doc().shots.includes(target);
        const invalidate=()=>{sequence++;note.replaceChildren();};
        function add(card={}){
            const box=document.createElement('fieldset');box.dataset.castCard='';
            box.innerHTML=`<div class="o-row"><label>角色名 <input data-cast="name" required placeholder="如：小林"></label>
              <select aria-label="出镜方式" data-cast="appearance"><option value="on_camera">出镜</option><option value="voice_only">仅旁白</option></select>
              <button type="button" data-cast-remove>移除角色</button></div><div class="o-grid"></div>`;
            box.querySelector('input').value=card.name||'';
            box.querySelector('select').value=card.appearance||'on_camera';
            for(const [key,title] of Object.entries(castFields)){
                const label=document.createElement('label'), choice=document.createElement('select');
                choice.dataset.cast=key;label.textContent=title+' ';
                choice.append(new Option('不绑定',''));
                for(const [aid,asset] of ctx.assets())if(asset.kind===(key==='voice'?'audio':'image'))
                    choice.append(new Option(asset.name+' · '+aid.slice(0,8),aid));
                if(card[key]&&![...choice.options].some(o=>o.value===card[key]))choice.append(new Option('待重连 · '+card[key].slice(0,8),card[key]));
                choice.value=card[key]||'';label.append(choice);box.querySelector('.o-grid').append(label);
            }
            box.querySelector('[data-cast-remove]').onclick=()=>{box.remove();invalidate();};
            list.append(box);invalidate();
        }
        for(const c of target.castBindings||[])add(c);
        if(!target.castBindings?.length)add();
        form.oninput=invalidate;
        form.querySelector('[data-cast-add]').onclick=()=>add();
        async function apply(save){
            if(!current())throw Error('草稿已改变，请重新打开角色设置。');
            const seq=++sequence, p=envelope(),s=p.doc.shots.find(row=>row.id===p.current);
            const before=[s.prompt,s.simplePrompt,p.doc.global,...(s.events||[]).map(e=>e.text)]
                .some(text=>/<(Picture|Audio|Video) [0-9]+>/.test(text))?structuredClone(p):null;
            const cards=[...list.children].map(box=>Object.fromEntries([...box.querySelectorAll('[data-cast]')].map(el=>[el.dataset.cast,el.value.trim()||null])));
            if(cards.length)s.castBindings=cards;else delete s.castBindings;
            const old=p.aliasMaps[s.id], next=Object.fromEntries([...ctx.tokenMap(s)].map(([aid,alias])=>[alias,aid]));
            for(const text of [s.prompt,s.simplePrompt,p.doc.global,...(s.events||[]).map(e=>e.text)])
                for(const tag of String(text||'').match(/@(image|audio|video)\d+\b/g)||[])
                    if(old[tag]&&old[tag]!==next[tag])throw Error('角色变更会改变 '+tag+' 的对象，请先保留对应素材到本镜素材栏，或修改引用。');
            p.aliasMaps[s.id]=next;
            note.textContent='核对实际素材编号中…';
            let report;
            try{
                report=await request('compile',{project:p,shot_id:s.id});
                if(before&&seq===sequence&&current()){
                    const prior=await request('compile',{project:before,shot_id:s.id});
                    const mapped=r=>r.shots.find(a=>a.id===s.id)?.literal_slots||{};
                    const nextSlots=mapped(report);
                    for(const [tag,aid] of Object.entries(mapped(prior)))
                        if(nextSlots[tag]!==aid)throw Error('角色变更会改变 '+tag+' 的对象，请先保留对应素材到本镜素材栏，或修改引用。');
                }
            }
            catch(error){if(seq===sequence&&current())throw error;return;}
            if(seq!==sequence||!current())return;
            assertCast(p,report,[s.id]);
            const shot=report.shots.find(a=>a.id===s.id);
            note.innerHTML=castSummary(shot)+'<p>普通提示词（编译预览，不改原文）</p><pre style="white-space:pre-wrap">'+esc(shot.prompt)+'</pre>'+
                [...(report.errors||[]),...(report.warnings||[])].map(row=>'<p>'+esc(row.message)+'</p>').join('');
            if(!save||!report.ready)return;
            ctx.checkpoint();
            if(cards.length)target.castBindings=cards;else delete target.castBindings;
            target.rev=(target.rev||0)+1;
            editEpoch++;ctx.render();draft();dialog.close();notify('本镜角色已应用，可撤销；未生成。');
        }
        const run=save=>apply(save).catch(e=>{note.textContent=e.message;});
        form.querySelector('[data-cast-preview]').onclick=()=>run(false);
        form.onsubmit=e=>{e.preventDefault();run(true);};
    }
    function openReferenceScope() {
        const doc = ctx.doc(), token = contextToken();
        const activeIds = new Set(doc.sharedRefs || []);
        const boardCells = new Map((doc.referenceBoards || []).flatMap(board=>board.cells.map(cell=>[cell.id,cell.asset_id])));
        for (const shot of doc.shots) {
            if (shot.mode !== 'text') for (const id of shot.refs || []) activeIds.add(id);
            for (const id of Object.values(shot.referenceBoardCells || {})) if (boardCells.has(id)) activeIds.add(boardCells.get(id));
        }
        const rules = new Map((doc.referenceScope || []).map(row=>[row.asset_id,row]));
        const ids = [...new Set([...activeIds,...rules.keys()])];
        const scopeJSON = stableJSON(doc.referenceScope || []);
        let cursor = 0;
        const shotRows = doc.shots.map((s,i)=>{
            const seconds = shotDuration(s);
            const end = cursor === null ? NaN : cursor + Math.ceil(seconds*24);
            const span = Number.isSafeInteger(end) && end>cursor ? `[${cursor}, ${end})` : '待修正镜头时长';
            cursor = span.startsWith('[') ? end : null;
            return {id:s.id,name:s.name,span,index:i+1};
        });
        const kindNames = {image:'图',video:'视频',audio:'音频'};
        const options = ids.map(id=>{const a=ctx.assets().get(id)||{};return `<option value="${esc(id)}">${esc(a.name || '已移除素材')} · ${esc(kindNames[a.kind] || '参考')} · ${esc(id.slice(0,8))}${rules.has(id)?' · 已设范围':''}</option>`;}).join('');
        showDialog('参考生效范围', `<p>只限制已用为参考的素材，不设置新用途。按镜头或全片帧区间选；只在完整镜头生效，不能在单次采样中途切换。视频伴音默认随视频，可按镜关闭。不会静音驱动录音或最终原声。</p>
            ${options ? `<form data-ref-scope-form><label>素材 <select data-ref-scope-asset>${options}</select></label>
            <label>生效方式 <select data-ref-scope-mode><option value="all">不限范围（默认）</option><option value="shots">只在指定镜头</option><option value="frames">按全片帧区间</option></select></label>
            <fieldset data-ref-scope-shots hidden><legend>选择镜头</legend><div class="o-grid">${shotRows.map(row=>`<label><input type="checkbox" data-ref-scope-shot="${esc(row.id)}"> 第 ${row.index} 镜 ${esc(row.name)} · ${esc(row.span)}</label>`).join('')}</div></fieldset>
            <div data-ref-scope-frame-box hidden><label>全片帧区间（24 fps，每行一段，含开始不含结束）<textarea rows="4" data-ref-scope-frames placeholder="0-96&#10;192-288"></textarea></label>
            <details><summary>查看各镜帧边界</summary><ol>${shotRows.map(row=>`<li>${esc(row.name)} · ${esc(row.span)}</li>`).join('')}</ol></details></div>
            <fieldset hidden data-ref-audio-box><legend>参考视频伴音 · 勾选的镜头才使用（画面范围不变）</legend>
                <div class="o-grid">${shotRows.map(row=>'<label><input type="checkbox" data-ref-audio-shot="'+esc(row.id)+'"> 第 '+row.index+' 镜 '+esc(row.name)+'</label>').join('')}</div>
            </fieldset>
            <p data-ref-scope-note role="status"></p><button type="submit">应用范围</button> <small>先应用再切换素材；应用后可撤销，不提交生成。</small></form>`
            : '<p>暂无已分配的参考素材。先在镜头素材或参考板里分配用途。</p>'}`);
        const form = $('[data-ref-scope-form]');
        if (!form) return;
        const input = form.querySelector('[data-ref-scope-asset]'), mode = form.querySelector('[data-ref-scope-mode]');
        const frames = form.querySelector('[data-ref-scope-frames]'), note = form.querySelector('[data-ref-scope-note]');
        const checks = [...form.querySelectorAll('[data-ref-scope-shot]')];
        const soundBox = form.querySelector('[data-ref-audio-box]');
        const sounds = [...soundBox.querySelectorAll('[data-ref-audio-shot]')];
        function display() {
            form.querySelector('[data-ref-scope-shots]').hidden = mode.value !== 'shots';
            form.querySelector('[data-ref-scope-frame-box]').hidden = mode.value !== 'frames';
        }
        function loadRule() {
            const row = rules.get(input.value);
            const asset = ctx.assets().get(input.value);
            soundBox.hidden = asset?.kind !== 'video' || !asset.has_audio;
            for (const el of sounds) el.checked = !row?.mute_audio_shots?.includes(el.dataset.refAudioShot);
            mode.value = row?.shot_ids ? 'shots' : row?.ranges ? 'frames' : 'all';
            frames.value = (row?.ranges || []).map(([a,b])=>`${a}-${b}`).join('\n');
            for (const item of checks) item.checked = !!row?.shot_ids?.includes(item.dataset.refScopeShot);
            note.textContent = !activeIds.has(input.value) ? '此素材目前未分配参考用途；可清除旧规则，不会删素材。'
                : row?.shot_ids?.some(id=>!shotRows.some(shot=>shot.id===id)) ? '有镜头已移除，请确认剩余镜头后重新应用。' : '';
            display();
        }
        input.onchange = loadRule;
        mode.onchange = display;
        loadRule();
        form.onsubmit = event=>{
            event.preventDefault();
            try {
                if (token !== contextToken() || ctx.doc() !== doc || stableJSON(doc.referenceScope || []) !== scopeJSON
                    || !form.isConnected || !$('[data-dialog]').open) throw Error('项目已改变，请重开参考范围再应用。');
                let row = null;
                if (mode.value === 'shots') {
                    const shot_ids=checks.filter(item=>item.checked).map(item=>item.dataset.refScopeShot);
                    if (!shot_ids.length) throw Error('请选择至少一个镜头；清除规则请改为“不限范围”。');
                    row = {asset_id:input.value,shot_ids};
                } else if (mode.value === 'frames') {
                    const ranges=frames.value.trim().split(/[\n,，;；]+/).map(value=>{
                        const hit = value.trim().match(/^(\d+)\s*[-–]\s*(\d+)$/);
                        const span = hit ? [Number(hit[1]),Number(hit[2])] : [];
                        if (span.length!==2 || !span.every(Number.isSafeInteger) || span[0]>=span[1])
                            throw Error('请输入有效整数区间，例如 0-96（结束大于开始，末帧不含）。');
                        return span;
                    });
                    row = {asset_id:input.value,ranges};
                }
                const muted = soundBox.hidden ? [] : sounds.filter(el=>!el.checked).map(el=>el.dataset.refAudioShot);
                if (muted.length) row = {...(row || {asset_id:input.value}),mute_audio_shots:muted};
                const next = (doc.referenceScope || []).filter(previous=>previous.asset_id!==input.value);
                if (row) next.push(row);
                ctx.checkpoint();
                if (next.length) doc.referenceScope = next; else delete doc.referenceScope;
                editEpoch++;
                ctx.render(); draft();
                $('[data-dialog]').close();
                notify('参考范围已写入草稿，可撤销；运行前请查看编译预检。');
            } catch (error) { note.textContent = error.message; }
        };
    }
    function viewURL(item) {
        if (!item || !item.filename) return "";
        const url = directorViewEndpoint(location.href);
        url.searchParams.set("filename", item.filename);
        url.searchParams.set("type", item.type || "output");
        if (item.subfolder) url.searchParams.set("subfolder", item.subfolder);
        if (item.format) url.searchParams.set("format", item.format);
        return url.href;
    }
    async function watchJob(promptId, recipe, shotId, owner) {
        if (leaving) return "detached";
        if (stopWatchingJob) stopWatchingJob();
        let timer = null;
        let unknownPolls = 0;
        let lastPollError = null, failures = 0, nextRead = 0, querying = false;
        const controller = new AbortController();
        let resolveCompletion;
        const completion = new Promise(resolve => { resolveCompletion = resolve; });
        activeJobId = promptId;
        lastJobDialog = null;
        $("[data-service=\"job-status\"]").hidden = false;
        rememberJob(promptId, recipe, shotId, owner);
        showActiveJob(false);
        const finish = (state = "cancelled") => { controller.abort(); if (timer) clearInterval(timer); timer = null; if (stopWatchingJob === finish) { stopWatchingJob = null; $("[data-service=\"job-status\"]").hidden = true; } resolveCompletion(state); };
        stopWatchingJob = finish;
        const poll = async (manual = false) => {
            if (querying || stopWatchingJob !== finish || (!manual && Date.now() < nextRead)) return;
            querying = true;
            try {
                const data = await request("jobs/" + encodeURIComponent(promptId),undefined,'GET',controller.signal);
                if (activeJobId !== promptId || stopWatchingJob !== finish) return;
                if (data.prompt_id !== undefined && data.prompt_id !== promptId) {
                    throw Error("Core 返回了另一任务的状态，未采用这次响应");
                }
                lastPollError = null; failures = nextRead = 0;
                const state = $("[data-job-state]");
                if (data.state === "unknown") {
                    unknownPolls += 1;
                    if (state) state.textContent = "Core 尚未返回任务状态，继续等待注册…";
                    if (unknownPolls >= 20) {
                        finish("unknown");
                        activeJobId = null;
                        forgetJob(promptId);
                        notify("Core 未保留该任务状态；不会重复提交，原草稿仍保留。 ");
                    }
                    return;
                }
                unknownPolls = 0;
                if (data.state === "needs_review") {
                    finish("needs_review");
                    activeJobId = null;
                    forgetJob(promptId);
                    const belongsHere = owner === projectId && ctx.doc().shots.some(shot => shot.id === shotId);
                    if (belongsHere) ctx.recordResult({project_id:owner,shot_id:shotId,prompt_id:promptId,
                        state:"needs_review",outputs:{},recipe,integrity_error:data.integrity_error,submitted_at:Date.now()/1000});
                    const body=`<p>${esc(data.integrity_error || "原请求回执或输出需要核对。")}</p><p>已停止跟踪；没有自动重采样、覆盖已接受成片或修改草稿。</p><details><summary>任务详情</summary><pre>${esc(JSON.stringify({prompt_id:promptId,state:data.state,integrity_error:data.integrity_error},null,2))}</pre></details>`;
                    lastJobDialog=[promptId,"任务回执需要核对",body];
                    $("[data-service=\"job-status\"]").hidden=false;
                    showJobDialog(...lastJobDialog);
                    notify(belongsHere?"任务回执需要核对；原记录和编辑保留，没有自动重采样。":"原项目任务回执需要核对；当前项目未改动，没有自动重采样。");
                    return;
                }
                if (state && !["success", "error", "cancelled"].includes(data.state)) {
                    const progress = data.progress?.fraction == null ? "" : ` · ${Math.round(data.progress.fraction * 100)}%`;
                    state.textContent = "Core 状态：" + directorTaskLabel(data.state) + progress + " · 任务 ID " + promptId;
                    if (activeBatch) setBatchProgress(batchLabel + " · " + directorTaskLabel(data.state) + progress);
                }
                if (["success", "error", "cancelled"].includes(data.state)) {
                    finish(data.state);
                    activeJobId = null;
                    forgetJob(promptId);
                    const videos = directorOutputVideos(data);
                    const belongsHere = owner === projectId && ctx.doc().shots.some(shot => shot.id === shotId);
                    if (belongsHere) {
                        const record = { project_id: owner, shot_id: shotId, prompt_id: promptId, state: data.state, outputs: data.outputs || {}, recipe, submitted_at: Date.now() / 1000 };
                        if (data.state === "success" && videos.length) completedResults.set(shotId, record);
                        ctx.recordResult(record);
                        loadResults(owner, false).catch(error => notify("任务记录已在当前页面，跨次打开的记录暂无法同步：" + error.message));
                    }
                    if (data.state === "cancelled") {
                        const body=`<p>Core 已取消此任务；原记录与编辑保留，没有自动重采样。</p><details><summary>任务详情</summary><pre>${esc(JSON.stringify({prompt_id:promptId,state:data.state,status:data.status},null,2))}</pre></details>`;
                        lastJobDialog=[promptId,"导演台任务已取消",body];
                        $("[data-service=\"job-status\"]").hidden=false;
                        showJobDialog(...lastJobDialog);
                        notify(belongsHere?"任务已取消；原记录和编辑保留，没有自动重采样。":"原项目任务已取消；当前项目未改动，没有自动重采样。");
                        return;
                    }
                    const failure = (data.status?.messages || []).filter(item => item[0] === "execution_error").at(-1)?.[1];
                    const reason = failure ? `<div class="o-warn"><strong>失败节点：${esc(failure.node_type || failure.node_id || "未知")}</strong><p>${esc(failure.exception_message || "请展开任务详情查看错误")}</p></div>` : "";
                    const media = videos.map(item => {
                        const url = viewURL(item);
                        return url ? `<video controls preload="metadata" style="max-width:100%;max-height:55vh" src="${esc(url)}"></video>` : "";
                    }).join("");
                    const reuseRows = Array.isArray(data.stage_reuse) ? data.stage_reuse : [];
                    const reuseLabels = { verified_hit: "已复用完成阶段 · 本次采样 0 次", miss_saved: "已采样并保存阶段", refreshed: "已重新采样并保存新阶段", uncertified_executed: "此组合正常采样，未启用持久复用", disabled_executed: "正常重新采样" };
                    const reuseInfo = reuseRows.length ? `<p>${reuseRows.map(row => esc(`阶段 ${row.node_id}：${reuseLabels[row.status] || row.status}`)).join("；")}</p>` : "";
                    lastJobDialog = [promptId, data.state === "success" ? "导演台任务结果" : "导演台生成失败",
                        `<p>所属项目：${esc(owner || "旧记录未标注")} · 镜头：${esc(shotId)} · ${esc(recipe || "director")}</p>${reason}${reuseInfo}${media || "<p>本次没有可播放的视频条目。</p>"}<details><summary>任务详情与原始错误</summary><pre>${esc(JSON.stringify({ prompt_id: promptId, state: data.state, status: data.status, outputs: data.outputs }, null, 2))}</pre></details>`];
                    $("[data-service=\"job-status\"]").hidden = false;
                    if (data.state === "success" && videos.length && !belongsHere) {
                        showJobDialog(promptId, "原项目任务已完成", `<p>所属项目：${esc(owner || "旧记录未标注") }；没有写入当前镜头。请打开原项目查看成片。</p>${media}`);
                        notify("原项目任务已完成；当前项目的镜头结果未改动。");
                    } else if (data.state === "success" && videos.length) {
                        if ($("[data-dialog]").open && $("[data-dialog]").dataset.jobId === promptId) $("[data-dialog]").close();
                        notify(isLowPreview({recipe}) ? "一采试镜已生成。在版本列表选择这次试镜即可出高清；试镜不会自动采用为成片。"
                            : "第 " + (ctx.doc().shots.findIndex(shot => shot.id === shotId) + 1) + " 镜已生成；点镜头卡或“镜头成片”即可直接播放。");
                    } else {
                        showJobDialog(promptId, data.state === "success" ? "生成完成但未找到视频" : "导演台生成失败",
                            `<p>${data.state === "success" ? "Core 完成，但输出没有可播放视频；任务保留。" : "Core 返回失败，原任务记录已保留。"} · ${esc(recipe || "director")}</p>${reason}${reuseInfo}${reuseRows.some(row => ["verified_hit", "miss_saved", "refreshed"].includes(row.status)) ? "<p>已完成阶段保留；保持采样设置后重试可继续解码／导出。</p>" : ""}${media || "<p class=\"o-muted\">本次没有可播放的视频条目。</p>"}<details><summary>任务详情与原始错误</summary><pre>${esc(JSON.stringify({ prompt_id: promptId, state: data.state, status: data.status, outputs: data.outputs }, null, 2))}</pre></details>`);
                        notify(data.state === "success" ? "未找到视频输出；可从任务状态查看详情，当前编辑保留。" : "生成失败；没有自动重采样，可从任务状态查看详情，当前编辑保留。");
                    }
                }
            } catch (error) {
                // A transient browser/Core disconnect must not resubmit the job.
                if (activeJobId !== promptId || stopWatchingJob !== finish) return;
                if (error.status === 404) {
                    finish("unknown");
                    activeJobId = null;
                    forgetJob(promptId);
                    notify("Core 已找不到该任务记录；不会重复提交，原草稿仍保留。 ");
                    return;
                }
                if(lastPollError!==error.message)notify("生成状态暂时无法读取，任务不会重复提交：" + error.message);
                lastPollError=error.message;
                const delay = Math.min(15000, 1500 * (2 ** Math.min(4, failures++)));
                nextRead = failures > 1 ? Date.now() + delay : 0;
                const state = $("[data-job-state]");
                if(state)state.textContent='状态读取失败，约 '+Math.ceil(delay/1000)+' 秒后重试；点「查看进度」可立即核对。';
            } finally { querying = false; }
        };
        finish.refresh = () => poll(true);
        timer = setInterval(poll, 1500);
        void poll();
        return completion;
    }
    async function generate(variation = false, takeOperation = null) {
        if (busy) { showActiveJob(); return; }
        const field = $("[data-shot-seed]");
        if (!variation && field?.checkValidity && !field.checkValidity()) { field.reportValidity(); return; }
        busy = true;
        try {
            const shotId = ctx.current();
            const shot = ctx.doc().shots.find(item => item.id === shotId);
            let seed = directorSeed(shot);
            // Persist before submission. A lost response must retry this same seed and request.
            if (variation || (shot.seed == null && takeOperation?.kind !== 'promote_preview')) {
                ctx.checkpoint();
                if (variation) seed = newDirectorSeed(seed);
                shot.seed = seed;
                if (field) { field.value = String(seed); field.setCustomValidity?.(""); }
                draft();
            }
            const project = envelope();
            const data = await submitGenerate(project, shotId, seed, takeOperation);
            rememberJob(data.prompt_id, data.recipe, shotId, project.id);
            if (project.id === projectId && ctx.doc().shots.some(shot => shot.id === shotId)) ctx.recordResult({ project_id: project.id, shot_id: shotId, prompt_id: data.prompt_id, state: "pending", outputs: {}, recipe: data.recipe });
            notify("已提交正式 Core 任务，断线只轮询原任务，不会重复提交。");
            await watchJob(data.prompt_id, data.recipe, shotId, project.id);
        } finally { busy = false; }
    }
    async function takePreview(record = null) {
        if (!record) return generate(false, {kind:'low_preview'});
        if (record.shot_id !== ctx.current() || !isLowPreview(record) ||
            !record.request_id || !record.low_stage?.artifact_sha256 || record.state !== 'success')
            throw Error('请选择本镜有已验证潜空间的一采试镜；未提交任务。');
        return generate(false, {kind:'promote_preview',request_id:record.request_id});
    }
    async function loadModels() {
        try {
            const models = await request("models");
            if (embedded) parent.postMessage({type:'t8-director:core',connected:true},location.origin);
            return models;
        } catch(error) {
            if (embedded) parent.postMessage({type:'t8-director:core',connected:false},location.origin);
            throw error;
        }
    }
    async function prepareBundle(includeResults=true,includeRadar=false) {
        const project=envelope(),context=contextToken(),snapshot=JSON.stringify(project);
        const result=await request('bundles/prepare',{project,include_results:includeResults,include_radar:includeRadar});
        if(context!==contextToken()||snapshot!==JSON.stringify(envelope()))return null;
        return result;
    }
    async function buildBundle(plan) {
        const path=`bundles/${encodeURIComponent(plan.project_id)}/${encodeURIComponent(plan.id)}`;
        const result=await request(path+'/build',{confirm_contents:true});
        return {...result,download_url:new URL(path+'/file',base).href};
    }
    async function uploadBundle(file,signal) {
        if(!file||!file.name.toLowerCase().endsWith('.zip'))throw Error('请选择导演台工程 ZIP');
        if(file.size>20*1024**3+12*1024**2)throw Error('工程包超过20GiB上限');
        const body=new FormData();body.append('file',file);
        const response=await fetch(new URL('bundle-imports',base),{method:'POST',credentials:'same-origin',body,signal});
        const result=await response.json();if(!response.ok)throw Error(result.error||'工程包检查失败');
        return {...result,new_project_id:id()};
    }
    async function applyBundle(plan) {
        // Persist the exact target before sending: uncertain retries must not create duplicates.
        const target={id:plan.id,new_project_id:plan.new_project_id};
        try{localStorage.setItem('t8director.lastBundleImport',JSON.stringify(target));}catch{notify('浏览器无法记住导入请求，请保留新项目 ID：'+target.new_project_id);}
        return request(`bundle-imports/${encodeURIComponent(plan.id)}/apply`,{new_project_id:plan.new_project_id,confirm_new_project:true});
    }
    async function lastBundleImport() {
        let target;try{target=JSON.parse(localStorage.getItem('t8director.lastBundleImport')||'null');}catch{return null;}
        if(!target?.id||!target?.new_project_id)return null;
        return {...await request('bundle-imports/'+encodeURIComponent(target.id)),new_project_id:target.new_project_id};
    }
    function filmUrls(result) {
        if(result.ready){
            const path=`films/${encodeURIComponent(result.project_id)}/${encodeURIComponent(result.id)}`;
            result.manifest_url=new URL(path,base).href;
            result.entries=result.entries.map((entry,index)=>({...entry,media_url:new URL(path+'/media/'+index,base).href}));
        }
        return result;
    }
    async function prepareFilm() {
        const project=envelope(),context=contextToken(),snapshot=JSON.stringify(project);
        const result=await request('films/prepare',{project});
        if(context!==contextToken()||snapshot!==JSON.stringify(envelope()))return null;
        return filmUrls(result);
    }
    async function filmRepairNotes(film,input) {
        if(!film?.id||film.project_id!==projectId)throw Error('整片不属于当前项目，请重新准备。');
        const origin=contextToken();
        const path=`films/${encodeURIComponent(film.project_id)}/${encodeURIComponent(film.id)}/repair-notes`;
        const result=await request(path,input?{...input,film_sha256:film.sha256}:undefined);
        return origin===contextToken()?result:null;
    }
    async function filmRhythm(film,action,value){
        if(!film?.id||film.project_id!==projectId)throw Error('整片不属于当前项目，请重新准备。');
        const project=envelope(),origin=contextToken(),before=JSON.stringify(project);
        const path='films/'+encodeURIComponent(film.project_id)+'/'+encodeURIComponent(film.id)+'/rhythm';
        const result=await request(path,{project,film_sha256:film.sha256,action,value});
        if(origin!==contextToken()||before!==JSON.stringify(envelope()))throw Error('草稿或工程已变化；没有套用旧节奏结果。');
        return result;
    }
    function mixPath(film,analysisId){
        if(!film?.id||film.project_id!==projectId)throw Error('整片不属于当前项目，请重新准备。');
        return `films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/mix/${encodeURIComponent(analysisId)}`;
    }
    const filmMix={
        async prepare(film,dialogue,music,metrics){
            const input=envelope(),snapshot=JSON.stringify(input),origin=contextToken(),analysisId=id();
            const result=await request(mixPath(film,analysisId),{project:input,film_sha256:film.sha256,dialogue_asset:dialogue,music_asset:music},"POST",metrics?.signal,metrics);
            if(origin!==contextToken()||snapshot!==JSON.stringify(envelope())||result.id!==analysisId||result.film_sha256!==film.sha256)throw Error('工程或固定成片变化，未采用旧波形。');
            return result;
        },
        async render(film,analysis,recipe,solo,metrics){
            const origin=contextToken(),renderId=id(),path=mixPath(film,analysis.id)+'/renders/'+encodeURIComponent(renderId);
            const result=await request(path,{analysis_sha256:analysis.sha256,recipe,solo},"POST",metrics?.signal,metrics);
            if(origin!==contextToken()||result.id!==renderId||result.analysis_sha256!==analysis.sha256||result.film_sha256!==film.sha256)throw Error('工程或固定成片变化，未采用旧试听。');
            return {...result,url:new URL(path+'/wav',base).href};
        },
    };
    async function filmDialogue(film, planId, takeId, input) {
        if(!film?.id||film.project_id!==projectId)throw Error('整片不属于当前项目，请重新准备。');
        const origin=contextToken();
        const path=`films/${encodeURIComponent(film.project_id)}/${encodeURIComponent(film.id)}/dialogue/${encodeURIComponent(planId)}`;
        const route=takeId?path+'/'+encodeURIComponent(takeId):path;
        const result=await request(route,input);
        if(origin!==contextToken())return null;
        return takeId?{...result,media_url:new URL(route+'/media',base).href}:result;
    }
    async function prepareComparison(keys) {
        const original=envelope(),context=contextToken(),snapshot=JSON.stringify(original),shotId=ctx.current();
        const records=ctx.versions?.()||[];
        if(!Array.isArray(keys)||keys.length!==2||keys[0]===keys[1]||keys.some(key=>!records.some(row=>row.shot_id===shotId&&directorResultKey(row)===key&&row.state==='success'&&directorOutputVideos(row).length===1)))throw Error('请选择本镜两个不同的、各有一个成片的成功版本');
        const films=await Promise.all(keys.map(async key=>{
            const project=structuredClone(original),shot=project.doc.shots.find(row=>row.id===shotId);
            shot.adoptedResultId=key;delete shot.filmTrim;project.doc.shots=[shot];project.current=shotId;
            return filmUrls(await request('films/prepare',{project}));
        }));
        if(context!==contextToken()||shotId!==ctx.current()||snapshot!==JSON.stringify(envelope()))return null;
        const failed=films.find(film=>!film.ready);
        if(failed)throw Error((failed.errors||[]).map(error=>error.message).join('；')||'无法固定对比媒体');
        return films.map(film=>({...film.entries[0],comparison_project_id:original.id}));
    }
    async function prepareFrame(key) {
        const project=envelope(),context=contextToken(),snapshot=JSON.stringify(project),shotId=ctx.current();
        if(!(ctx.versions?.()||[]).some(row=>row.shot_id===shotId&&directorResultKey(row)===key&&row.state==='success'&&directorOutputVideos(row).length===1))throw Error('请选择本镜包含唯一成片的成功版本');
        const shot=project.doc.shots.find(row=>row.id===shotId);
        shot.adoptedResultId=key;delete shot.filmTrim;project.doc.shots=[shot];project.current=shotId;
        const result=filmUrls(await request('films/prepare',{project}));
        if(context!==contextToken()||shotId!==ctx.current()||snapshot!==JSON.stringify(envelope()))return null;
        if(!result.ready)throw Error((result.errors||[]).map(row=>row.message).join('；')||'无法准备成片');
        return result;
    }
    async function extractFrame(film,frame) {
        if(film.project_id!==projectId)throw Error('成片不属于当前项目');
        const result=await request(`films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/frames`,{index:0,frame});
        return {...result,asset:{...result.asset,url:new URL('assets/'+result.asset.id,base).href}};
    }
    async function prepareTransition(activeId) {
        const project=envelope(),snapshot=JSON.stringify(project),context=contextToken();
        if(project.current!==activeId)throw Error('请选择当前镜头后重试。');
        const result=await request('transitions/prepare',{project,active_id:activeId});
        if(context!==contextToken()||snapshot!==JSON.stringify(envelope()))return null;
        return {...result,assets:result.assets.map(materialize)};
    }
    async function startFilmExport(film,options) {
        if(film.project_id!==projectId)throw Error('整片属于之前的项目，请回到对应项目再导出');
        const target={project_id:projectId,film_id:film.id,job_id:id()};
        try{localStorage.setItem('t8director.filmExport:'+projectId,JSON.stringify(target));}catch{notify('浏览器无法记住导出任务，请保留任务 ID：'+target.job_id);}
        await request(`films/${encodeURIComponent(target.project_id)}/${encodeURIComponent(target.film_id)}/exports/${encodeURIComponent(target.job_id)}`,options);
        return target;
    }
    function filmLutPath(film,suffix=''){
        if(film.project_id!==projectId)throw Error('整片属于之前的项目');
        return new URL(`films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/lut${suffix}`,base);
    }
    const filmLut={
        async upload(film,file,signal){
            const response=await fetch(filmLutPath(film),{method:'POST',body:file,signal,credentials:'same-origin'});
            const result=await response.json();
            if(!response.ok)throw Error(result.error||'LUT 校验失败');
            return result;
        },
        async preview(film,options,signal){
            const response=await fetch(filmLutPath(film,'/preview'),{method:'POST',signal,credentials:'same-origin',
                headers:{'Content-Type':'application/json'},body:JSON.stringify(options)});
            if(!response.ok)throw Error((await response.json()).error||'预览失败');
            if(response.headers.get('Content-Type')!=='image/png')throw Error('预览未返回 PNG');
            return response.blob();
        },
    };
    async function filmExportStatus(target=null) {
        if(!target){try{target=JSON.parse(localStorage.getItem('t8director.filmExport:'+projectId)||'null');}catch{return null;}}
        if(!target||target.project_id!==projectId)return null;
        const origin=contextToken(),path=`films/${encodeURIComponent(target.project_id)}/${encodeURIComponent(target.film_id)}/exports/${encodeURIComponent(target.job_id)}`;
        const job=await request(path);
        if(origin!==contextToken())return null;
        return {...job,target,download_url:new URL(path+'/file',base).href};
    }
    const captionRequests=new Map();
    function captionUrls(result,target) {
        const path=`films/${encodeURIComponent(result.project_id)}/${encodeURIComponent(result.film_id)}/captions/${encodeURIComponent(result.id)}`;
        return {...result,target,manifest_url:new URL(path,base).href,
            srt_url:new URL(path+'/file/srt',base).href,vtt_url:new URL(path+'/file/vtt',base).href,
            translation_srt_url:result.formats?.['translation-srt']?new URL(path+'/file/translation-srt',base).href:null,
            translation_vtt_url:result.formats?.['translation-vtt']?new URL(path+'/file/translation-vtt',base).href:null};
    }
    async function prepareFilmCaptions(film,payload) {
        if(film.project_id!==projectId)throw Error('字幕属于之前的项目，请回到对应项目再保存');
        const origin=contextToken(),key='t8director.filmCaption:'+projectId;
        const input=structuredClone(payload);
        let target=captionRequests.get(key);
        if(!target)try{target=JSON.parse(storageRead('localStorage',key)||'null');}catch{target=null;}
        if(!target||target.project_id!==projectId||target.film_id!==film.id||stableJSON(target.input)!==stableJSON(input)){
            target={project_id:projectId,film_id:film.id,caption_id:id(),input};
            captionRequests.set(key,target);
            if(!storageWrite('localStorage',key,JSON.stringify(target)))notify('浏览器无法记住字幕任务，请下载字幕稿保留输入；任务 ID：'+target.caption_id);
        }
        const path=`films/${encodeURIComponent(target.project_id)}/${encodeURIComponent(target.film_id)}/captions/${encodeURIComponent(target.caption_id)}`;
        const result=await request(path,input);
        if(origin!==contextToken())return null;
        return captionUrls(result,target);
    }
    async function filmCaptionStatus(target=null) {
        if(!target){target=captionRequests.get('t8director.filmCaption:'+projectId);if(!target)try{target=JSON.parse(storageRead('localStorage','t8director.filmCaption:'+projectId)||'null');}catch{return null;}}
        if(!target||target.project_id!==projectId)return null;
        const origin=contextToken(),path=`films/${encodeURIComponent(target.project_id)}/${encodeURIComponent(target.film_id)}/captions/${encodeURIComponent(target.caption_id)}`;
        const result=await request(path);
        if(origin!==contextToken())return null;
        return captionUrls(result,target);
    }
    async function reopenFilmCaptionDraft(film) {
        if(film.project_id!==projectId)throw Error('字幕不属于当前工程。');
        const origin=contextToken(),project=JSON.stringify(envelope());
        const saved=await filmCaptionStatus();
        if(!saved)return null;
        if(origin!==contextToken()||project!==JSON.stringify(envelope()))throw Error('工程已变化，未恢复旧字幕。');
        const path=`films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/captions/reopen`;
        const result=await request(path,{source_film_id:saved.film_id,caption_id:saved.id,film_sha256:film.sha256});
        if(origin!==contextToken()||project!==JSON.stringify(envelope())||result.draft?.film_sha256!==film.sha256)throw Error('工程已变化，未恢复旧字幕。');
        return result;
    }
    async function importFilmSpeechTrack(film,shotId,report,confirmed) {
        if(film.project_id!==projectId)throw Error('冻结整片不属于当前项目');
        const origin=contextToken();
        const result=await request(`films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/captions/speech-track`,
            {shot_id:shotId,report,confirm_media_match:confirmed});
        return origin===contextToken()?result:null;
    }
    function maskPath(film,index,authorId){
        if(film.project_id!==projectId)throw Error('遮罩属于之前的项目，请回到对应采用版本');
        return `films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/masks/${index}/${encodeURIComponent(authorId)}`;
    }
    const maskAuthor={
        async load(film,index,authorId){const token=contextToken(),result=await request(maskPath(film,index,authorId));return token===contextToken()?result:null;},
        async save(film,index,authorId,draft){const token=contextToken(),result=await request(maskPath(film,index,authorId),draft);return token===contextToken()?result:null;},
        async frame(film,index,frame){if(film.project_id!==projectId)throw Error('项目已切换');const token=contextToken(),result=await request(`films/${encodeURIComponent(projectId)}/${encodeURIComponent(film.id)}/mask-frames/${index}/${frame}`);return token===contextToken()?result:null;},
        async export(film,index,authorId){const path=maskPath(film,index,authorId),token=contextToken(),result=await request(path+'/export',{});const url=new URL(path+'/file',base);url.searchParams.set('sha',result.author_sha256);return token===contextToken()?url.href:null;},
        models:()=>request('mask-propagation/models'),
        async tracking(film,index,authorId,runId,input){const path=maskPath(film,index,authorId)+'/propagation',token=contextToken();const value=await request(runId?path+'/'+encodeURIComponent(runId):path,input);if(token!==contextToken())return null;
            const run=runId?value:value.run;return run?{...run,current:runId?true:value.current,downloadUrl:new URL(path+'/'+encodeURIComponent(run.id)+'/file',base).href}:null;},
        async suggestion(film,index,authorId,runId,frame){const token=contextToken(),value=await request(maskPath(film,index,authorId)+'/propagation/'+encodeURIComponent(runId)+'/frames/'+frame);return token===contextToken()?value:null;}
    };
    function captionASRPath(target){return `films/${encodeURIComponent(target.project_id)}/${encodeURIComponent(target.film_id)}/captions/asr/${encodeURIComponent(target.job_id)}`;}
    const captionASR={
        models:()=>request('caption-asr/models'),
        async start(film,shotId,options){
            if(film.project_id!==projectId)throw Error('冻结整片不属于当前项目');
            const origin=contextToken(),target={project_id:projectId,film_id:film.id,job_id:id()};
            storageWrite('localStorage','t8director.captionASR:'+projectId,JSON.stringify(target));
            const result=await request(captionASRPath(target),{film_sha256:film.sha256,shot_id:shotId,...options});
            return origin===contextToken()?{...result,target}:null;
        },
        async status(target){const origin=contextToken(),result=await request(captionASRPath(target));return origin===contextToken()?{...result,target}:null;},
        cancel:target=>request(captionASRPath(target)+'/cancel',{}),
        async last(){let target;try{target=JSON.parse(storageRead('localStorage','t8director.captionASR:'+projectId)||'null');}catch{return null;}return target?this.status(target):null;}
    };
    async function configurationEvidence(record) {
        const project=envelope(),baseJSON=JSON.stringify(project),context=contextToken(),current=ctx.current();
        const sequence=++configurationRequest,key=directorResultKey(record);
        const selected=()=>typeof ctx.selectedResultKey==='function'?ctx.selectedResultKey():key;
        const fresh=()=>context===contextToken()&&current===ctx.current()&&sequence===configurationRequest&&
            baseJSON===JSON.stringify(envelope())&&selected()===key;
        const completed=record?structuredClone(record):null;
        let draft=null,frozen=null,draft_error=null,frozen_error=null;
        try{
            const digest=await sha256UTF8(baseJSON);
            if(!fresh())return null;
            draft=await request('radar/inspect',{project,shot_id:current,base_json:baseJSON,base_sha256:digest});
        }catch(error){draft_error=error.message;}
        if(!fresh())return null;
        if(completed?.snapshot_available&&completed.request_id&&completed.origin!=='external'){
            try{frozen=await request(`snapshots/${encodeURIComponent(project.id)}/${encodeURIComponent(completed.request_id)}`);}
            catch(error){frozen_error=error.message;}
            if(!fresh())return null;
        }
        return {draft,frozen,completed,draft_error,frozen_error};
    }
    async function showVersion(record) {
        const sequence = ++versionRequest;
        versionCopy=null;
        conversionVersionDialog=null;
        if (record?.origin === 'external') {
            const conversion=record.conversion;
            const link=`external-takes/${encodeURIComponent(projectId)}/${encodeURIComponent(record.external_take_id)}`;
            const adopted=ctx.doc().shots.some(shot=>shot.adoptedResultId==='external:'+record.external_take_id);
            const info=conversion?`<p><strong>衍生转换件</strong> · ${conversion.byte_copy?'原字节复制':'按所选时钟另存'} · ${esc(conversion.settings.fps)} fps · ${esc(conversion.output_depth)} 位</p><p>重复 ${esc(conversion.duplicated_frames)} 帧；未使用 ${esc(conversion.dropped_source_frames)} 个源帧。原素材保持不变。</p><a href="${esc(new URL(link+'/frame-map',base).href)}" download>保存源帧映射</a> ${adopted?'<p>请先更换当前采用版本，再撤回此件。</p>':'<button data-service="withdraw-external-conversion">撤回转换件</button>'}`:'';
            showDialog('外部成片版本', `<p>外部导入 · 不可精确重采样。来源类别只是人工标签，不证明模型、seed或采样祖先；仍可播放、采用、编辑范围与取帧。</p>${info}<details><summary>来源和时钟详情</summary><pre>${esc(JSON.stringify({take_id:record.external_take_id,media_sha256:record.media_sha256,provenance_category:record.provenance_category,media:record.media,source_timing:record.source_timing,decoded_clock:record.decoded_clock,...(conversion?{conversion}:{})},null,2))}</pre></details>`);
            if(conversion&&!adopted) conversionVersionDialog={context:contextToken(),sequence,link,project:projectId,receipt_sha256:record.receipt_sha256,button:$('[data-service="withdraw-external-conversion"]')};
            return;
        }
        if (!record?.snapshot_available || !record.request_id) {
            showDialog("版本详情", "<p>此版本未保存完整配置快照，不能精确还原。成片仍可播放、下载与采用。</p>");
            return;
        }
        const context = contextToken(), current = ctx.current();
        const result = await request(`snapshots/${encodeURIComponent(projectId)}/${encodeURIComponent(record.request_id)}`);
        if (context !== contextToken() || current !== ctx.current() || sequence !== versionRequest) return;
        if ($('[data-dialog]').open||otherModalOpen()) { notify('版本配置已读取；请关闭当前编辑窗口后再次查看。'); return; }
        const frozenInput = result.snapshot?.report?.shots?.find?.(shot=>shot?.id===record.shot_id)?.reference_submission?.content_sha256;
        const draftInput = latestSnapshot === JSON.stringify(envelope()) ?
            latest?.shots?.find(shot=>shot.id===current)?.reference_submission?.content_sha256 : null;
        const inputStatus = frozenInput ? `<p>此版本素材与提示词身份：<code>${esc(frozenInput)}</code></p>`+
            (draftInput && draftInput !== frozenInput ?
                '<p class="o-warn">当前草稿的素材、用途或提示词与此版本不同；此版本的审核不适用于新输入。</p>' : '') : '';
        showDialog("版本配置快照", result.complete
            ? `<p>生成时保存的只读配置，不是当前草稿。种子：${esc(result.snapshot.seed)}；配方：${esc(result.snapshot.recipe)}。</p>${inputStatus}<pre>${esc(configurationEvidenceText({frozen:result,completed:record}))}</pre><button data-service="copy-version">复制此版设置为新草稿</button><p>新建独立工程，不覆盖当前页；只还原此镜实际种子，其它镜头保留当时草稿。模型文件或环境变化可能使结果不同。</p><details><summary>完整项目、素材身份与实际编译图</summary><pre>${esc(JSON.stringify(result.snapshot, null, 2))}</pre></details>`
            : `<p>${esc(result.reason)}</p>`);
        if(result.complete)versionCopy={owner:projectId,request:record.request_id,target:id(),context,sequence};
    }
    async function showExternalTake(assetId) {
        if ($('[data-dialog]').open || otherModalOpen()) { notify('请先关闭当前编辑窗口。'); return; }
        const project=envelope(),shotId=ctx.current(),asset=project.assets.find(row=>row.id===assetId);
        if(!asset||asset.kind!=='video'||asset.missing)throw Error('请选中已上传且可用的视频素材');
        const key=`t8director.external:${projectId}:${shotId}:${assetId}`;
        let pending=pendingRequests.get(key);
        if(!pending){try{pending=JSON.parse(storageRead('sessionStorage',key)||'null');}catch{throw Error('原外片登记缓存损坏，请先在版本列表核对，不会自动另起请求');}}
        if(pending&&(pending.input?.project?.id!==projectId||pending.input?.shot_id!==shotId||pending.input?.asset_id!==assetId||typeof pending.input?.take_id!=='string'))throw Error('原外片登记身份不一致，请先核对版本列表');
        externalTakeDialog={context:contextToken(),snapshot:JSON.stringify(project),project,shotId,assetId,key,pending};
        showDialog('登记外部成片版本', `<p>仅将「${esc(asset.name)}」的完整原片登记到当前镜头版本列表。先保存项目；不会生成、采用、裁改原片或虚构模型/seed，来源类别只是人工标签。</p>${pending?'<p>上次响应未确认：以下保留原请求，点击重试；当前新编辑不会覆盖原请求。</p>':''}<label>版本名称<input data-external-label maxlength="200" required value="${esc(pending?.input?.label||asset.name.slice(0,200))}" ${pending?'disabled':''}></label><label>来源类别<select data-external-category ${pending?'disabled':''}>${[['external','外部原片'],['local_mux','本地音画合成'],['upscaled','后期放大'],['repaired','后期修复']].map(([value,label])=>`<option value="${value}" ${(pending?.input?.provenance_category||'external')===value?'selected':''}>${label}</option>`).join('')}</select></label><p>实测完整视频/音轨/PTS。变帧率、含多个音轨或缺少时钟时会拒绝，不静默转换；登记后仍须手动采用。非24fps或非零起点的导出另需明确处理。</p><button data-service="register-external-take">${pending?'重试原登记请求':'确认登记为外片版本'}</button>${pending?'':' <button data-service="preview-external-conversion">预览并另存转换件</button><div data-normalize-panel aria-live="polite"></div>'}`);
        externalTakeDialog.labelElement=$('[data-external-label]');
        externalTakeDialog.categoryElement=$('[data-external-category]');
    }
    function externalTakeCurrent(ticket) {
        return ticket&&ticket===externalTakeDialog&&ticket.context===contextToken()&&ticket.shotId===ctx.current()&&
            $('[data-dialog]').open&&ticket.labelElement===$('[data-external-label]')&&ticket.categoryElement===$('[data-external-category]');
    }
    async function previewExternalConversion(videoIndex = null) {
        const ticket=externalTakeDialog;
        if(!externalTakeCurrent(ticket)||ticket.pending)throw Error('转换窗口已过时，请重新打开');
        if(ticket.snapshot!==JSON.stringify(envelope()))throw Error('请先保存当前工程，再从视频素材预览转换');
        const panel=$('[data-normalize-panel]');
        panel.textContent='正在读取原片的实际画轨、音轨与逐帧时间…';
        const epoch = ticket.previewEpoch = (ticket.previewEpoch || 0) + 1;
        try {
            ticket.preview = null;
            const p=await request('external-takes/conversion-preview',{project_id:ticket.project.id,asset_id:ticket.assetId,
                ...(videoIndex === null ? {} : {video_index:videoIndex})});
            if(!externalTakeCurrent(ticket)||epoch!==ticket.previewEpoch||panel!==$('[data-normalize-panel]'))return;
            const asset=ticket.project.assets.find(row=>row.id===ticket.assetId);
            if(!p||p.source_sha256!==asset?.sha256||!/^[a-f0-9]{64}$/.test(p.preview_sha256||'')||!Array.isArray(p.audio_tracks))
                throw Error('源素材与预览身份不符，未创建转换件');
            ticket.preview=p;
            const first=p.first_time,flags=[p.variable_rate?'变帧率':'固定帧率',p.rotation_degrees?`显示旋转 ${p.rotation_degrees}°`:'无显示旋转',p.sar?.num!==p.sar?.den?'非方形像素':'方形像素'];
            panel.innerHTML=`<p><strong>转换预览：</strong>${esc(p.width)} × ${esc(p.height)} · ${esc(p.bit_depth)} 位 · ${esc(flags.join(' / '))} · ${esc(p.frames)} 帧 · 首帧 ${esc(first.num)}/${esc(first.den)} 秒</p>
                <p>只写新的衍生件，可稍后撤回。帧可能重复或丢弃，会保存实际映射；选定音轨对齐画面起点、补缺／截尾并重新封装为 AAC。已经匹配的普通 24 fps MP4 可保留原字节。</p>
                ${p.bit_depth===10?'<p class="o-warn">另存保留 10 位色彩。部分浏览器无法播放 10 位 H.264；遇到这种情况请下载用本地播放器查看原精度，整片标准导出仍是 8 位。</p>':''}
                ${p.video_tracks?.length ? `<label>主画轨<select required data-normalize-video>
                    <option value="">请选择画轨，切换后重新检测帧时钟</option>
                    ${p.video_tracks.map(t=>`<option value="${esc(t.index)}" ${videoIndex===t.index?'selected':''}>轨道 ${esc(t.index)} · ${esc(t.width)}×${esc(t.height)} · ${esc(t.title||t.codec||'')}</option>`).join('')}
                </select></label>` : ''}
                <label>目标固定帧率<select data-normalize-fps><option value="24">24 fps（与标准整片兼容）</option><option value="48">48 fps</option><option value="72">72 fps</option></select></label>
                <label>显示方向<select data-normalize-rotation required>${p.rotation_degrees?'<option value="">请选择方向</option>':''}<option value="apply">按相机显示方向</option><option value="ignore">保留编码画面的方向</option></select></label>
                <label>唯一交付音轨<select data-normalize-audio required>${p.audio_tracks.length?'<option value="">请选择音轨</option>':''}<option value="silent">不带音轨</option>${p.audio_tracks.map(t=>`<option value="${esc(t.index)}">轨道 ${esc(t.index)} · ${esc(t.language||'语言未标')} ${esc(t.title||'')} · ${esc(t.channels)} 声道</option>`).join('')}</select></label>
                <div data-mix-box hidden>
                    <label>多声道处理<select data-mix-mode>
                        <option value="original">保留原声道</option>
                        <option value="stereo">下混为立体声，保留中置对白</option>
                    </select></label>
                    <label hidden data-layout-box>原片布局未标明，请根据原片选择<select data-layout></select></label>
                    <small data-mix-status></small>
                </div>
                <p><button data-service="copy-normalized-reference">另存为本镜参考素材</button> <button data-service="register-normalized-take">确认另存并登记为新版</button></p>
                <small>参考副本可单独试听、设为参考，不替换已有引用，不创建成片版本。多声道参考请选下混或静音。</small>`;
            const video = panel.querySelector('[data-normalize-video]');
            if (video) video.onchange = () => {
                if (video.value) previewExternalConversion(Number(video.value)).catch(e=>notify(e.message));
            };
            const audio = panel.querySelector('[data-normalize-audio]');
            const mode = panel.querySelector('[data-mix-mode]'), layout = panel.querySelector('[data-layout]');
            const layouts = {3:['3.0'],4:['4.0','quad'],5:['5.0','5.0(side)'],6:['5.1','5.1(side)'],7:['7.0'],8:['7.1']};
            const refresh = () => {
                const track = p.audio_tracks.find(t=>String(t.index)===audio.value);
                const multi = track?.channels > 2;
                const choices = layouts[track?.channels] || [];
                const unknown = !track?.layout || track.layout==='unknown';
                panel.querySelector('[data-mix-box]').hidden=!multi;
                mode.options[1].disabled = !choices.length || (!unknown && !choices.includes(track.layout));
                if(!multi || mode.options[1].disabled) mode.value='original';
                layout.required = multi && unknown && mode.value==='stereo';
                panel.querySelector('[data-layout-box]').hidden=!layout.required;
                layout.replaceChildren(new Option('请选择，不自动猜测',''),...choices.map(v=>new Option(v,v)));
                panel.querySelector('[data-mix-status]').textContent = '原始布局：'+(track?.layout||'未标明')+'。原片不变。';
            };
            audio.onchange=()=>{ mode.value='original'; refresh(); };
            mode.onchange=refresh;
            refresh();
        }catch(error){
            if(!externalTakeCurrent(ticket)||epoch!==ticket.previewEpoch||panel!==$('[data-normalize-panel]'))return;
            panel.textContent='未取得转换预览：'+error.message;
            throw error;
        }
    }
    async function withdrawExternalConversion(button) {
        const ticket=conversionVersionDialog;
        const dialog=$('[data-dialog]');
        if(!ticket||ticket.button!==button||!dialog.open||ticket.context!==contextToken()||ticket.sequence!==versionRequest)
            throw Error('当前不是可撤回的转换件');
        const result=await request(ticket.link+'/withdraw',{receipt_sha256:ticket.receipt_sha256});
        if(result?.withdrawn!==true||result.files_deleted!==false)throw Error('撤回结果未确认，请刷新版本列表');
        if(ticket!==conversionVersionDialog||ticket.context!==contextToken()||!dialog.open||ticket.button!==$('[data-service="withdraw-external-conversion"]'))return;
        dialog.close();conversionVersionDialog=null;
        await loadResults(ticket.project,false);
        notify('已撤回此转换件；原片、映射与已保存的文件未删除。');
    }
    async function registerExternalTake(convert = false, reference = false) {
        const ticket=externalTakeDialog;
        if(!ticket||ticket.context!==contextToken()||ticket.shotId!==ctx.current()||!$('[data-dialog]').open||ticket.labelElement!==$('[data-external-label]')||ticket.categoryElement!==$('[data-external-category]'))throw Error('登记窗口已过时，请重新打开');
        if(!ticket.pending&&ticket.snapshot!==JSON.stringify(envelope()))throw Error('草稿已改变，保留当前编辑，请关闭后重新登记');
        const label=$('[data-external-label]');if(!reference&&!label.reportValidity())return;
        if(reference&&ticket.pending)throw Error('请先核对上次外片登记结果');
        let pending=ticket.pending;
        if(!pending){
            let conversion=null;
            if(convert){
                const fps=$('[data-normalize-fps]'),rotation=$('[data-normalize-rotation]'),audio=$('[data-normalize-audio]');
                if(!ticket.preview||!fps||!rotation||!audio)throw Error('先读取实拍转换预览');
                const video=$('[data-normalize-video]'), mode=$('[data-mix-mode]'), layout=$('[data-layout]');
                if((video&&!video.reportValidity())||!rotation.reportValidity()||!audio.reportValidity()||
                    (layout?.required&&!layout.reportValidity()))return;
                conversion={source_sha256:ticket.preview.source_sha256,preview_sha256:ticket.preview.preview_sha256,
                    fps:Number(fps.value),rotation:rotation.value,audio_index:audio.value==='silent'?null:Number(audio.value),
                    ...(video?{video_index:Number(video.value)}:{}),
                    ...(mode?.value==='stereo'?{mix_stereo:true}:{}),
                    ...(layout?.required?{input_layout:layout.value}:{})};
            }
            if (reference) {
                const copy = await request('external-takes/conversion-reference',
                    {project_id:ticket.project.id,asset_id:ticket.assetId,conversion});
                if (!externalTakeCurrent(ticket) || ticket.snapshot!==JSON.stringify(envelope())) {
                    notify('已生成参考副本，当前镜头有变化，未覆盖草稿。使用相同选择可再次取回。');
                    return;
                }
                if (!copy?.id || copy.kind!=='video'||!copy.sha256) throw Error('参考副本未能核实');
                const shot=ctx.doc().shots.find(s=>s.id===ticket.shotId);
                ctx.checkpoint();
                ctx.assets().set(copy.id,materialize(copy));
                if(!shot.tray.includes(copy.id))shot.tray.push(copy.id);
                shot.selected=copy.id;
                editEpoch++; draft(); ctx.render();
                $('[data-dialog]').close(); externalTakeDialog=null;
                notify('参考副本已加入本镜素材。请试听并按需设为参考；原来的引用和成片未改变。');
                return;
            }
            pending={input:{project:structuredClone(ticket.project),shot_id:ticket.shotId,asset_id:ticket.assetId,
                take_id:id(),label:label.value,provenance_category:$('[data-external-category]').value,...(conversion?{conversion}:{})}};
            ticket.pending=pending;
        }
        pendingRequests.set(ticket.key,pending);
        if(!storageWrite('sessionStorage',ticket.key,JSON.stringify(pending)))throw Error('浏览器无法保存原登记请求，未提交。请恢复本标签存储后重试，当前工程和原片保持不变。');
        let result;
        try{result=await request('external-takes',pending.input);}
        catch(error){if(error.data?.registration_state==='not_registered'){pendingRequests.delete(ticket.key);storageRemove('sessionStorage',ticket.key);ticket.pending=null;}throw error;}
        const record=result.record;
        if(pending.input.conversion&&record?.conversion?.settings?.preview_sha256!==pending.input.conversion.preview_sha256)
            throw Error('转换回执未绑定原预览；保留原请求，请核对版本列表');
        if(record?.external_take_id!==pending.input.take_id||record?.shot_id!==ticket.shotId||record?.origin!=='external'||record?.can_resample!==false||record?.snapshot_available!==false)throw Error('登记响应身份不完整，保留原请求，请先核对版本列表');
        pendingRequests.delete(ticket.key);storageRemove('sessionStorage',ticket.key);
        if(ticket!==externalTakeDialog||ticket.context!==contextToken()||ticket.shotId!==ctx.current()||ticket.labelElement!==$('[data-external-label]')){notify('先前项目的外片已登记；当前工程、镜头与编辑窗口保持不变。');return;}
        $('[data-dialog]').close();externalTakeDialog=null;
        try{await loadResults(projectId,false);notify(result.withdrawn?'该历史转换件已撤回；重试未另建结果。':pending.input.conversion?'转换件已另存且登记。原片未改；可在输出预览试听、采用或查源帧映射。':'外片版本已真实登记；未采用、未改动草稿、没有提交生成。可切到输出预览并手动采用。');}
        catch(error){notify('外片已登记，但版本列表暂未刷新：'+error.message+'；请重新打开当前项目核对，不用重复登记。');}
    }
    async function copyVersion(button) {
        const copy=versionCopy,dialog=$('[data-dialog]');
        if(!copy||copy.context!==contextToken())throw Error('版本窗口已过时，请重新打开版本详情');
        button.disabled=true;
        const html=dialog.innerHTML;
        try{
            const saved=await request(`snapshots/${encodeURIComponent(copy.owner)}/${encodeURIComponent(copy.request)}/copy`,{new_project_id:copy.target});
            if(copy!==versionCopy||copy.context!==contextToken()||!dialog.open||dialog.innerHTML!==html||otherModalOpen()){notify('版本新草稿已保存，可在“打开项目”中查找；当前草稿未改变。');return;}
            showDialog('版本新草稿已保存',`<p>当前工程未改变；新草稿已独立保存。不包含旧工程的成片采用状态，也没有提交生成。</p><button data-open-project="${esc(saved.id)}">打开版本新草稿</button>`);
            versionCopy=null;
        }finally{button.disabled=false;}
    }
    async function submitGenerate(project, shotId, seed, takeOperation = null) {
        const submissionOrigin=contextToken();
        const input = {project, shot_id:shotId, seed, ...(takeOperation ? {take_operation:takeOperation} : {})};
        const encoded = JSON.stringify(input);
        const fingerprintBytes = crypto.subtle ? await crypto.subtle.digest('SHA-256', new TextEncoder().encode(encoded)) : null;
        const fingerprint = fingerprintBytes ? [...new Uint8Array(fingerprintBytes)].map(value=>value.toString(16).padStart(2,'0')).join('') : encoded;
        const key = `t8director.request.${project.id}.${shotId}`;
        let pending = null;
        const raw = storageRead('sessionStorage',key);
        try { pending = pendingRequests.get(key) || (raw && JSON.parse(raw)); }
        catch { throw Error('原生成请求恢复记录损坏；请从任务列表核对，未创建新请求。'); }
        if(pending && !pending.request_id)throw Error('原生成请求身份损坏；未创建新请求，请保留本地记录并核对任务。');
        if(pending && !pending.input && pending.fingerprint!==fingerprint){
            // Upgrade old fingerprint-only recovery records from the immutable
            // server snapshot, never reconstruct the old input from a new draft.
            try{
                const original=await request(`snapshots/${encodeURIComponent(project.id)}/${encodeURIComponent(pending.request_id)}`);
                const source=original.snapshot;
                if(!original.complete||source?.project?.id!==project.id||source.shot_id!==shotId)throw Error('未取得完整原请求快照');
                pending.input={project:source.project,shot_id:source.shot_id,seed:source.seed,
                    ...(source.take_operation ? {take_operation:source.take_operation} : {})};
            }catch(error){
                pendingRequestReview={key,request_id:pending.request_id,context:contextToken()};
                if(!otherModalOpen())showDialog('旧生成请求需核对',`<p>原请求 ID：${esc(pending.request_id)}</p><p>尚未取得原始配置：${esc(error.message)}。没有提交新任务。请先查看任务列表；仅在确认需要另起任务后放弃本页重试身份。</p><button data-service="task-list">查看任务列表</button><button data-service="abandon-request">已核对，放弃原重试身份</button>`);
                throw Error('旧生成请求尚未确认，未自动改用新配置；请核对原任务或在确认窗口显式放弃重试身份。');
            }
        }
        if (pending?.input && (pending.input.project?.id !== project.id || pending.input.shot_id !== shotId)) throw Error('原请求身份与当前镜头不符，未提交任务。');
        if (!pending) pending = {request_id:id(),fingerprint,input:structuredClone(input)};
        else if (!pending.input) pending.input = structuredClone(input);
        if (stableJSON(pending.input) !== stableJSON(input)) notify('正在核对上次失联请求：使用原配置和原请求 ID；当前新编辑仍保留，不会另起生成。');
        try {
            if(pending.input.take_operation){
                let features;
                try{features=await request('batch-features');}
                catch{throw Error('未能确认 Core 支持试镜协议；没有提交生成。');}
                if(features?.preview_take_protocol!==1 || submissionOrigin!==contextToken())
                    throw Error('Core 不支持当前试镜协议或项目已切换；未提交生成。');
            }
            pendingRequests.set(key,pending);
            const cached = storageWrite('sessionStorage',key,JSON.stringify(pending));
            if (!cached) notify('无法持久保护生成请求；本页内仍可安全重试，请勿刷新，任务 ID 将在响应后显示。');
            if(requiresMiddleProtocol(pending.input.project,[shotId])||requiresControlProtocol(pending.input.project,[shotId])||pending.input.project.doc.shots.some(s=>s.id===shotId&&s.castBindings?.length)){
                const report=await request('compile',{project:pending.input.project,shot_id:shotId});
                assertMiddleProtocol(pending.input.project,report,[shotId]);
                assertControlProtocol(pending.input.project,report,[shotId]);assertCast(pending.input.project,report,[shotId]);
                if(submissionOrigin!==contextToken())throw Error('项目已切换，没有提交原关键帧任务；原请求身份保留。');
            }
            const data = await request('generate', {...pending.input,client_id:tab,request_id:pending.request_id});
            pendingRequests.delete(key); storageRemove('sessionStorage',key);
            return data;
        } catch (error) {
            // Only an explicit server confirmation made before reservation/queue
            // may release an ID. Network errors and ambiguous 4xx/5xx retain it.
            if(error.data?.submission_state==='not_submitted') {pendingRequests.delete(key);storageRemove('sessionStorage',key);}
            if(error.data?.prompt_id)error.message += ' · 原任务 ID：' + error.data.prompt_id;
            throw error;
        }
    }
    function showBatchStatus(status) {
        const rows = (status.items || []).map((item, index) =>
            `<li>批次 ${index + 1}：${item.delivery_pending?'原任务已完成计算，等待核对该任务的成片':esc(directorTaskLabel(item.state))}${ctx.doc().shots.some(shot=>shot.id===item.shot_id)?` <button data-service="locate-task" data-task-shot="${esc(item.shot_id)}">定位镜头</button>`:''}${item.prompt_id ? " · 任务 " + esc(item.prompt_id) : ""}</li>`).join("");
        const note = status.complete ? "全部镜头的输出文件身份已核对；画面与声音仍需观看验收。" :
            "只会在明确点击继续后处理冻结批次；未知／损坏状态不会自动重发。";
        const uncertain = (status.items || []).some(item => item.delivery_pending || ["queued", "running", "unknown"].includes(item.state));
        const first = status.items?.[status.next_index];
        showDialog("全部生成批次", `<p>批次 ID：${esc(status.id)} · ${esc(note)}</p><ol>${rows}</ol>` +
            (status.complete ? "" : `<button data-service="resume-batch">继续剩余镜头</button>` +
                (first?.retry_available ? `<button data-service="retry-batch">确认弃用旧尝试并重试第 ${status.next_index + 1} 镜</button>` : "") +
                (uncertain ? "" : `<button data-service="new-batch">另起全新批次（重新生成全部）</button>`)));
    }
    async function taskSnapshot(signal) {
        const origin=contextToken(),owner=projectId,batchId=savedBatchId(owner);
        const data=await readResults(owner,signal);
        let batch=null,batchError='';
        if(batchId)try{batch=await request('batches/'+encodeURIComponent(batchId),undefined,'GET',signal);}catch(error){if(error.name==='AbortError')throw error;batchError=error.message;}
        if(origin!==contextToken())return null;
        return {records:data.results||[],batch,batchError};
    }
    async function showTasks() {
        if(ctx.openTasks)return ctx.openTasks();
        const sequence=++tasksRequest,origin=contextToken(),owner=projectId,previousModal=$('[data-dialog]').innerHTML;
        const records=await loadResults(owner);
        const batchId=savedBatchId(owner);
        let batch=null,batchError='';
        if(batchId)try{batch=await request('batches/'+encodeURIComponent(batchId));}catch(error){batchError=error.message;}
        if(origin!==contextToken()||sequence!==tasksRequest)return;
        if(otherModalOpen()||($('[data-dialog]').open&&$('[data-dialog]').innerHTML!==previousModal)){notify('任务状态已更新；请关闭当前编辑窗口后再打开任务列表。');return;}
        const shots=ctx.doc().shots;
        const locate=(id)=>{const i=shots.findIndex(shot=>shot.id===id);return i<0?'原镜头已不在当前草稿':`<button data-service="locate-task" data-task-shot="${esc(id)}">第 ${i+1} 镜 · ${esc(shots[i].name||'未命名')}</button>`;};
        const rows=records.map(record=>`<li>${locate(record.shot_id)} <span>${esc(directorTaskLabel(record.state))}</span><small>${record.submitted_at?esc(new Date(record.submitted_at*1000).toLocaleString()):'时间未记录'}</small></li>`).join('');
        const frozen=batch?`<details open><summary>冻结批次 · ${batch.items.filter(item=>item.state==='success').length}/${batch.items.length}</summary><p class="o-tip">以提交时的顺序与种子继续，不跟随当前草稿重排。</p><ol>${batch.items.map((item,index)=>`<li>批次 ${index+1} · ${locate(item.shot_id)} · ${esc(directorTaskLabel(item.state))}</li>`).join('')}</ol>${batch.complete?'':`<button data-service="resume-batch">核对并继续剩余镜头</button>`}</details>`:'';
        showDialog('任务列表',`<p>仅当前项目。定位不会中断任务；暂停批次请使用底栏“本镜完成后暂停”。</p>${frozen}${batchError?`<p>旧批次暂不可读：${esc(batchError)}；没有自动重发。</p>`:''}<ul class="w-task-list">${rows||'<li>尚无生成记录。</li>'}</ul><button data-service="task-list">刷新任务状态</button>`);
    }
    async function refreshBatchButton(owner = projectId) {
        const button = $(".o-footer [data-service=\"resume-batch\"]");
        if (!button) return;
        const batchId = savedBatchId(owner);
        button.hidden = !batchId || owner !== projectId;
        if (!batchId || owner !== projectId) return;
        try {
            const state = await request("batches/" + encodeURIComponent(batchId));
            if (owner !== projectId || savedBatchId(owner) !== batchId) return;
            button.hidden = !!state.complete;
            button.textContent = state.complete ? "全部已完成" : `继续剩余镜头 · ${state.items.filter(item => item.state === "success").length}/${state.items.length}`;
        } catch (error) {
            if (owner === projectId && savedBatchId(owner) === batchId) { button.hidden = false; button.textContent = "核对旧批次"; notify("批次状态暂不可读；没有自动提交任务：" + error.message); }
        }
    }
    function setBatchProgress(text) {
        const field=$('[data-batch-progress]');
        if(field){field.hidden=!text;field.textContent=text;}
        if(ctx.root.dataset)ctx.root.dataset.runningBatch=String(!!text);
        reportActivity();
    }
    function pauseAfterShot() {
        if (!activeBatch || pauseBatch) return;
        pauseBatch = true;
        const b = $('[data-service="pause-batch"]');
        b.disabled = true;
        b.textContent = '将在本镜完成后暂停';
        reportActivity();
        notify('当前镜头继续完成，之后不再提交下一镜；不会中断 Core 或其他任务。');
    }
    async function runBatch(batchId, retryCursor) {
        if (leaving) return;
        if (busy) { showActiveJob(); return; }
        const origin = contextToken();
        busy = true;
        activeBatch = batchId; pauseBatch = false; reportActivity();
        setBatchProgress('正在核对批次…');
        const pauseButton = $('[data-service="pause-batch"]');
        pauseButton.hidden = false; pauseButton.disabled = false;
        pauseButton.textContent = '本镜完成后暂停';
        try {
            // A single click is the authorization for this sequential run.
            // Reloading the page only reads status and never enters this loop.
            for (;;) {
                const status = await request("batches/" + encodeURIComponent(batchId));
                if (origin !== contextToken() || status.project_id !== projectId || savedBatchId(status.project_id) !== batchId) {
                    notify("批次所属项目已切换；原任务不会写入当前项目，也不会继续提交后续镜头。"); return;
                }
                if (retryCursor && stableJSON(status.next_cursor) !== stableJSON(retryCursor)) {
                    throw Error("确认后的尝试已变化，未继续提交其他镜头。");
                }
                retryCursor = undefined;
                if (status.complete) { notify(`全部 ${status.items.length} 镜有输出文件，身份已核对；请实际观看音画。`); return; }
                if (leaving) return;
                if (pauseBatch) { notify('批次已暂停；已完成镜头与冻结配置保留，可继续剩余镜头。'); return; }
                const index = status.next_index, row = status.items?.[index];
                if (!row) throw Error("批次没有可核对的当前镜头。");
                batchLabel='批次 '+(index+1)+' / '+status.items.length+' 镜';
                setBatchProgress(batchLabel);
                const cursor = batchAttemptCursor(batchId, status, row);
                if (row.state !== "not_submitted" && !["queued", "running"].includes(row.state)) {
                    showBatchStatus(status);
                    notify(`第 ${index + 1} 镜为${directorTaskLabel(row.state)}，需要先核对，未提交后续镜头。`); return;
                }
                let promptId = row.prompt_id, recipe = "director";
                if (row.state === "not_submitted") {
                    // The server verifies all earlier media under the submission lock.
                    // The immutable server snapshot and deterministic request ID win
                    // over any edits made to the current browser draft.
                    const data = await request("batches/" + encodeURIComponent(batchId) + "/continue",
                        { client_id: tab, expected_cursor: cursor });
                    promptId = data.prompt_id; recipe = data.recipe;
                    if (!promptId) { const updated=await request("batches/" + encodeURIComponent(batchId)); if(origin===contextToken())showBatchStatus(updated); return; }
                    if ((data.shot_id !== undefined && data.shot_id !== row.shot_id) ||
                        (cursor && stableJSON(data.cursor) !== stableJSON(cursor))) {
                        throw Error("提交回执与当前尝试不符，未写入镜头；请刷新任务列表核对。");
                    }
                    // Already-submitted work must remain tracked even after a switch;
                    // only the subsequent submission intent is invalidated.
                    if (origin === contextToken() && status.project_id === projectId && ctx.doc().shots.some(shot => shot.id === row.shot_id)) {
                        ctx.recordResult({ project_id: status.project_id, shot_id: row.shot_id, prompt_id: promptId, state: "pending", outputs: {}, recipe });
                    }
                }
                if (!promptId) { showBatchStatus(status); notify("Core 尚未返回任务 ID；没有写入成片。"); return; }
                const observed = await watchJob(promptId, recipe, row.shot_id, status.project_id);
                if (origin !== contextToken()) return;
                if (observed !== "success") {
                    notify(`第 ${index + 1} 镜未完成；后续镜头未提交。`); return;
                }
                // Never trust the browser's success alone: next iteration checks
                // Core receipt, media bytes, and previous SHA on the server.
            }
        } catch (error) {
            notify("批次执行暂停，未自动重试提交：" + error.message);
        } finally {
            busy = false; activeBatch = null; pauseButton.hidden = true;
            setBatchProgress(''); reportActivity();
            if (!leaving) await refreshBatchButton();
        }
    }
    let reshootTicket=null, reshootEpoch=0;
    async function previewReshoot(verify=false){
        const origin=contextToken(), batch=envelope(), key=stableJSON(batch), epoch=++reshootEpoch;
        reshootTicket=null;
        const dialog=$('[data-dialog]');
        showDialog('补拍预览','<p data-reshoot-wait>正在核对成片、来源帧、当前输入与已采用版本…不会提交任务。</p>');
        let plan;
        try {
            plan=await request('reshoot-plan',{project:batch,verify_weights:verify});
        } catch (error) {
            if(epoch!==reshootEpoch||!dialog.open||!dialog.querySelector('[data-reshoot-wait]'))return;
            dialog.close();
            throw error;
        }
        if(epoch!==reshootEpoch||!dialog.open||!dialog.querySelector('[data-reshoot-wait]'))return;
        if(origin!==contextToken()||stableJSON(envelope())!==key){dialog.close();notify('项目已变化，请重新预览补拍。');return;}
        if(plan.schema!=='t8.director.reshoot.v1'||plan.project_id!==batch.id||
           !Array.isArray(plan.rows)||plan.rows.length!==batch.doc.shots.length||
           plan.rows.some((r,i)=>r.shot_id!==batch.doc.shots[i].id)||!/^[0-9a-f]{64}$/.test(plan.plan_sha256)){
            dialog.close();throw Error('补拍结果与工程不一致，未提交任务。');
        }
        const labels={keep:'可保留',rebuild:'需重算',unknown:'尚不能确定',missing:'缺片'};
        const rows=plan.rows.map((r,i)=>`<article class="o-asset"><label><input type="checkbox" data-reshoot-id="${esc(r.shot_id)}"
            ${r.ready?'checked':'disabled'}> 第 ${i+1} 镜 · ${esc(batch.doc.shots[i].name||'未命名')} · <b>${esc(labels[r.state]||labels.unknown)}</b></label>
            <p>${esc(r.reasons.join('；'))}</p></article>`).join('');
        const note=verify?'按原快照核对模型文件摘要；缺摘要时不推断一致。':'按编译输入判断，可保留只指现有成片，不是缓存命中。未读取大模型全文件。';
        showDialog('补拍预览',`<p>${note} 依赖旧取帧的镜头待上游确认后再补拍。提交只生成候选，不替换已采用版本。</p>
            <div class="o-grid">${rows}</div><div class="o-row">
            ${verify?'':'<button data-service="reshoot-verify">另核对模型内容（较慢）</button>'}
            <button data-service="reshoot-submit" ${plan.rows.some(r=>r.ready)?'':'disabled'}>补拍勾选镜头</button></div>`);
        reshootTicket={origin,key,epoch,guard:{plan_sha256:plan.plan_sha256,verify_weights:verify},
            ready:new Set(plan.rows.filter(r=>r.ready).map(r=>r.shot_id))};
    }
    async function submitReshoot(){
        const t=reshootTicket, dialog=$('[data-dialog]');
        if(!dialog.open||!t||t.epoch!==reshootEpoch||t.origin!==contextToken()||t.key!==stableJSON(envelope()))
            throw Error('工程已变化，请重新预览补拍。');
        const ids=[...dialog.querySelectorAll('[data-reshoot-id]:checked')].map(row=>row.dataset.reshootId);
        if(!ids.length||ids.some(sid=>!t.ready.has(sid)))throw Error('请勾选可补拍的镜头。');
        reshootTicket=null;dialog.close();
        await generateAll({scope:'selected',reshoot:{...t,ids}});
    }
    async function generateAll({fresh = false, scope = 'all', reshoot = null} = {}) {
        if (busy) { showActiveJob(); return; }
        busy = true;
        const batch = envelope();
        const selectedIds = new Set(reshoot?.ids || ctx.selectedShotIds?.() || []);
        const frozenVersions = structuredClone(ctx.versions?.() || []);
        let shots = [...batch.doc.shots];
        let batchId = null, comparisonNote = '';
        const origin = contextToken();
        try {
            const oldId = savedBatchId(batch.id);
            if (oldId && !fresh) {
                let old;
                try { old = await request("batches/" + encodeURIComponent(oldId)); }
                catch (error) {
                    if (error.status !== 404) throw error;
                    notify("服务端确认旧批次不存在；将重新建立当前项目的批次。");
                }
                if (origin !== contextToken()) return;
                if (old && !old.complete) { showBatchStatus(old); notify("仍有未完成的冻结批次；请先核对或明确继续。新草稿不会暗中替换旧批次。"); return; }
            }
            if(scope==='selected')shots=shots.filter(shot=>selectedIds.has(shot.id));
            if(scope==='ungenerated')shots=shots.filter(shot=>!frozenVersions.some(item=>item.shot_id===shot.id&&!isLowPreview(item)&&item.state==='success'&&directorOutputVideos(item).length));
            if(scope==='modified'){
                const changed=[];let unknown=0;
                for(const shot of shots){
                    const versions=frozenVersions.filter(item=>item.shot_id===shot.id);
                    const result=selectDirectorResult(versions,shot.adoptedResultId);
                    if(!result?.snapshot_available||!result.request_id){unknown++;continue;}
                    const source=await request(`snapshots/${encodeURIComponent(batch.id)}/${encodeURIComponent(result.request_id)}`);
                    const oldShot=source.snapshot?.project?.doc?.shots.find(item=>item.id===shot.id);
                    if(!source.complete||!oldShot){unknown++;continue;}
                    if(directorShotInputKey(batch.doc,shot,batch.assets)!==directorShotInputKey(source.snapshot.project.doc,{...oldShot,seed:source.snapshot.seed},source.snapshot.project.assets))changed.push(shot);
                }
                shots=changed;
                if(unknown)comparisonNote=`${unknown} 镜没有完整对照快照，未自动判定为已修改；可手动选择生成。`;
            }
            if(!shots.length){notify('当前范围没有需要生成的镜头；没有提交任务。'+comparisonNote);return;}
            if(origin!==contextToken()){notify('项目已切换，尚未提交批次。');return;}
            let features;
            try{features=await request('batch-features');}catch{notify('当前 Core 尚未确认新版批次协议。请保存项目，待现有任务结束后重启 Core；本次未提交生成。');return;}
            if(features.selection_version!==2){notify('Core 与页面批次版本不匹配；请更新并重启 Core。本次未提交生成。');return;}
            if(origin!==contextToken()){notify('项目已切换，尚未提交批次。');return;}
            const shot_ids=shots.map(shot=>shot.id);
            const seed_map=Object.fromEntries(shots.map(shot=>[shot.id,directorSeed(shot)]));
            const report = scope==='all' ? await request("compile", { project: batch }) : await request("compile", { project: batch, shot_ids });
            if(origin!==contextToken()){notify('项目已切换，尚未提交批次。');return;}
            assertMiddleProtocol(batch,report,shot_ids);
            assertControlProtocol(batch,report,shot_ids);assertCast(batch,report,shot_ids);
            if (!report.ready) {
                const issues = report.errors.map(error => {
                    const index = batch.doc.shots.findIndex(shot => shot.id === error.shot_id);
                    return (index >= 0 ? `第 ${index + 1} 镜「${batch.doc.shots[index].name}」：` : "全片素材：") + error.message;
                });
                showDialog("全部生成前检查 · 尚未提交任务", "<p>本次范围："+shots.length+" 镜。以下问题属于对应镜头；如果只想生成当前镜头，请关闭后使用“生成当前镜头”。</p><ul>" + issues.map(text => "<li>" + esc(text) + "</li>").join("") + "</ul>");
                notify("全片尚有未完成镜头，未提交任何生成任务；可以单独生成当前镜头。");
                return;
            }
            if(reshoot&&(origin!==contextToken()||reshoot.key!==stableJSON(envelope())))throw Error('补拍期间项目已切换或草稿变化，请重新核对。');
            batchId = id();
            saveBatchId(batch.id, batchId);
            const seed = 26091901;
            await request("batches", { batch_id: batchId, project: batch, seed, shot_ids, seed_map, ...(reshoot?{reshoot_guard:reshoot.guard}:{}) });
            if(comparisonNote)notify(comparisonNote);
        } catch (error) {
            notify("批次创建未确认；已保留批次 ID，可核对后继续，未自动重发：" + error.message);
            return;
        } finally { busy = false; }
        if (batchId && origin === contextToken()) await runBatch(batchId);
        else if (batchId) notify('项目已切换；冻结批次链接保留，未自动提交镜头，请核对后明确继续。');
    }
    async function exportGraph(kind) {
        const data = await request("export", { project: envelope(), shot_id: ctx.current() });
        download(kind === "workflow" ? "director-d1-preflight.workflow.json" : "director-d1-preflight.api.json", kind === "workflow" ? data.workflow : data.api_snapshot);
        notify("已导出原生 D1 CPU预检图／API快照，不是GPU生成工作流；不会排队。");
    }
    async function showCapabilities() {
        const data = await request("capabilities");
        const rows = (data.capabilities || []).map(item => {
            const state = item.state === "ready" ? "已注册入口" : "缺少入口节点";
            return `<article class="o-asset"><h3>${esc(item.label)} · ${esc(state)}</h3><p class="o-muted">${esc(item.note)}</p><small>${esc(item.entry_nodes.join(" · "))}</small><p class="o-tip">${esc(item.execution)}</p></article>`;
        }).join("");
        showDialog("D3 配套能力检查", `<p>这里列出当前 Core 已注册的正式入口；“已注册入口”不等于 GPU 成片或人审通过。点击后仍需进入对应原生工作流，避免把不同状态合同强行拼成一个万能按钮。</p><div class="o-grid">${rows}</div>`);
    }
    async function showD3Preflight() {
        const p = envelope(), epoch = projectEpoch, sequence = ++d3Request, snapshot = JSON.stringify(p);
        const data = await request("d3/preflight", { project: p, shot_id: p.current });
        if (epoch !== projectEpoch || sequence !== d3Request || snapshot !== JSON.stringify(envelope())) return;
        const rows = (data.capabilities || []).map(item => {
            const ready = item.state === "ready_for_native_workflow";
            const deps = (item.dependencies || []).map(dep => `${dep.ok ? "✓" : "!"} ${dep.detail}`).join("；");
            const files = (item.workflows || []).map(file => `<div class="o-row o-between"><code>${esc(file)}</code><button data-d3-handoff="${esc(item.id)}" data-d3-file="${esc(file)}">${file.toLowerCase().endsWith(".json") ? "下载工作流" : "下载说明"}</button></div>`).join("");
            const contract = item.contract || {};
            const steps = (contract.steps || []).map((step, index) => (index + 1) + ". " + step).join("；");
            const requires = (contract.requires || []).join("、");
            return `<article class="o-asset"><h3>${esc(item.label)} · ${ready ? "可交接原生路线" : "需先补依赖"}</h3><p>${esc(deps)}</p><p class="o-tip">继续步骤：${esc(steps || item.next_action)}</p><p class="o-tip">需要：${esc(requires || "由原生入口继续检查")}</p><div class="o-grid">${files}</div><div class="o-row o-gap"><button data-d3-package="${esc(item.id)}">导出当前镜头路线包</button></div><p class="o-tip">${esc(contract.boundary || item.next_action)}</p></article>`;
        }).join("");
        showDialog("当前镜头 · D3 逐项预检", `<p>镜头 ${esc(p.current)} 已按服务端 project/media_map 编译。这里的“可交接”只表示入口、依赖和项目合同通过，不会偷偷排队，也不代表 GPU 或人审通过。</p><div class="o-grid">${rows}</div><pre>${esc(JSON.stringify({ schema: data.schema, compile: data.compile, warning: data.warning }, null, 2))}</pre>`);
    }
    async function requestD3Graph(path) {
        const field = $("[data-shot-seed]");
        if (field?.checkValidity && !field.checkValidity()) { field.reportValidity(); return; }
        const project = envelope(), origin = contextToken(), shot_id = project.current;
        const seed = directorSeed(project.doc.shots.find(shot => shot.id === shot_id));
        const data = await request(path, { project, shot_id, seed });
        if (origin !== contextToken() || JSON.stringify(project) !== JSON.stringify(envelope())) {
            notify("当前镜头或草稿已变化，未使用过时的编译结果，请重试。");
            return;
        }
        return data;
    }
    async function compileD3() {
        const data = await requestD3Graph("d3/compile");
        if (!data) return;
        const types = Object.entries(data.nodes || {}).map(([id, node]) => id + ": " + node.class_type).join("\n");
        showDialog("D3 原生图已编译 · 未排队", "<p>路线：" + esc((data.d3_routes || []).join("、") || "默认原生") + "</p><p class=\"o-tip\">这里只证明节点图和依赖可以编译，不会加载模型、不提交队列，也不代表 GPU 或感知质量通过。</p><pre>" + esc(types + "\n\n" + JSON.stringify({ recipe: data.recipe, warning: data.warning }, null, 2)) + "</pre>");
    }
    async function exportEditableSplit() {
        const data = await requestD3Graph("d3/editable-split-workflow");
        if (!data) return;
        const suffix = data.recipe.includes('tail_resume') ? 'resume-tail' : 'full';
        download('director-hyperflow-separate-' + suffix + '.workflow.json', data.workflow);
        notify('已导出当前镜头的可编辑分离式图；未排队。仅 TAIL 恢复图仍需真实 HEAD 回执，画质与音画待验收。');
    }
    async function handoffD3(capability, file) {
        const data = await request("d3/handoff", { capability, file });
        downloadBytes(data.name, data.text ?? JSON.stringify(data.content, null, 2));
        notify("已下载原生路线副本：" + data.name + "；不会自动映射当前镜头或排队。");
    }
    async function packageD3(capability) {
        const data = await request("d3/package", { capability, project: envelope(), shot_id: ctx.current() });
        const stamp = new Date().toISOString().replace(/[:.]/g, "-");
        downloadBytes("director-" + capability + "-route-package-" + stamp + ".json", JSON.stringify(data, null, 2));
        notify("已导出 " + capability + " 路线包：包含当前项目快照、原生工作流和继续步骤；不会上传媒体或排队。");
    }
    async function openList() {
        const data = await request("projects");
        showDialog("打开服务端项目", `<p>先保存当前稿；载入会替换当前编辑页，但不删除任何素材或作品。</p><div class="o-grid">${data.projects.map(p => `<button data-open-project="${esc(p.id)}" ${p.error ? "disabled" : ""}>${esc(p.title || p.error)} · v${p.revision ?? "?"}</button>`).join("") || "还没有服务端项目，请先保存。"}</div>`);
    }
    function preserveUnknown(value, bytes, name) {
        importFile = { bytes, name };
        showDialog("未知工作流 · 原样保留／只读", `<p>这不是导演台 project.json，不会猜测或覆盖镜头。可下载原文件，再返回 ComfyUI 画布打开。</p><button data-service="original">下载原图（不改写）</button><pre>${esc(JSON.stringify(value, null, 2))}</pre>`);
    }
    $(".o-project .o-row").insertAdjacentHTML("afterbegin", '<button data-action="model-settings" aria-haspopup="dialog">模型设置</button><button data-service="save">保存项目</button><button data-service="copy">另存副本</button><button data-service="open">打开项目</button><button data-service="project">导出项目</button><button data-service="import">导入JSON</button>');
    $(".o-project h3").outerHTML = `<label>项目名称<input data-project-title aria-label="项目名称" value="${esc(title)}"></label>`;
    $(".o-footer .o-row").insertAdjacentHTML("beforeend", '<button data-service="capabilities">D3能力检查</button><button data-service="d3-preflight">当前镜头D3预检</button><button data-service="d3-compile">编译D3图</button><button data-service="split-workflow">导出 HyperFlow 分离图 EXP</button><button data-service="workflow">导出预检工作流</button><button data-service="api">导出API快照</button>');
    $(".o-footer .o-row").insertAdjacentHTML("beforeend", '<button data-service="job-status" hidden>查看进行中任务</button>');
    $(".o-footer .o-row").insertAdjacentHTML("beforeend", '<button data-service="resume-batch" hidden>继续剩余镜头</button>');
    $(".o-footer .o-row").insertAdjacentHTML("beforeend", '<button data-service="pause-batch" hidden>本镜完成后暂停</button>');
    $(".o-project .o-row").insertAdjacentHTML("beforeend", '<button data-service="reconnect" title="重新关联缺失的图片、视频或录音；不会删除文件或成品">重连素材</button>');
    $(".o-project .o-row").insertAdjacentHTML("beforeend", '<button data-service="reference-scope">参考生效范围</button><button data-service="shot-cast">本镜角色</button>');
    const importer = document.createElement("input"); importer.type = "file"; importer.accept = ".json"; importer.hidden = true; ctx.root.append(importer);
    importer.onchange = async () => {
        const ticket = beginProjectLoad();
        try {
            const file = importer.files[0];
            if (!file) return;
            const bytes = new Uint8Array(await file.arrayBuffer());
            if (!acceptProjectLoad(ticket)) return;
            let p = JSON.parse(new TextDecoder().decode(bytes));
            if (p.schema !== "t8.minimax_h3.director_project") { preserveUnknown(p, bytes, file.name); return; }
            p = (await request("validate", { project: p })).project; // One authoritative lossless migration.
            if (!acceptProjectLoad(ticket)) return;
            await request("compile", { project: p }); // Validation, including versions; missing media may remain draft.
            if (!acceptProjectLoad(ticket)) return;
            switchProject(p, ticket, "项目已导入草稿，尚未覆盖服务端；保存时检查版本冲突。");
        } catch (e) { notify("导入失败，当前项目保留：" + e.message); }
    };
    ctx.root.addEventListener("input", e => { editEpoch++; if (e.target.matches("[data-project-title]")) { title = e.target.value; scheduleDraft(); } else if (e.target.matches("[data-global],[data-field],[data-event]")) scheduleDraft(); });
    ctx.root.addEventListener("focusout", flushDraft);
    ctx.root.addEventListener("change", e => {
        if (!e.target.matches("[data-shot-seed]")) return;
        try {
            const seed = directorSeed({seed: e.target.value});
            const shot = ctx.doc().shots.find(item => item.id === ctx.current());
            if (shot.seed !== seed) { ctx.checkpoint(); shot.seed = seed; editEpoch++; draft(); }
            e.target.setCustomValidity("");
        } catch (error) { e.target.setCustomValidity(error.message); e.target.reportValidity(); notify(error.message); }
    });
    ctx.root.addEventListener("click", async e => {
        const b = e.target.closest("button"); if (!b || b.disabled) return;
        const action = b.dataset.service;
        if (!["check", "generate", "generate-all", "prompts"].includes(b.dataset.action) && !action && !b.dataset.openProject && !b.dataset.reconnectAsset && !b.dataset.d3Handoff && !b.dataset.d3Package) return;
        e.preventDefault(); e.stopImmediatePropagation();
        try {
            if (b.dataset.action === "generate") await generate();
            else if (action === "new-variation") await generate(true);
            else if (action === "task-list") await showTasks();
            else if (action === "copy-version") await copyVersion(b);
            else if (action === "preview-external-conversion") { b.disabled=true; try { await previewExternalConversion(); } finally { b.disabled=false; } }
            else if (action === "withdraw-external-conversion") { b.disabled=true; try { await withdrawExternalConversion(b); } finally { b.disabled=false; } }
            else if (action === "register-external-take" || action === "register-normalized-take" || action === "copy-normalized-reference") {
                const buttons=[...$('[data-dialog]').querySelectorAll('[data-service="register-external-take"],[data-service="register-normalized-take"],[data-service="copy-normalized-reference"],[data-service="preview-external-conversion"]')];
                for(const button of buttons)button.disabled=true;
                try { await registerExternalTake(action!=="register-external-take",action==="copy-normalized-reference"); } finally { for(const button of buttons)button.disabled=false; }
            }
            else if (action === "locate-task") {
                if(!ctx.doc().shots.some(shot=>shot.id===b.dataset.taskShot)){notify('该镜头不在当前草稿，冻结任务仍保留。');return;}
                $('[data-dialog]').close();ctx.locateIssue?.({shot_id:b.dataset.taskShot,field:'prompt'});
            }
            else if (action === "pause-batch") pauseAfterShot();
            else if (action === "locate-issue") {
                const issue = latest?.errors?.[Number(b.dataset.issueIndex)];
                if (!issue) { notify("检查已过时，请重新检查当前镜头。"); return; }
                $("[data-dialog]").close();
                ctx.locateIssue?.(issue);
                if(issue.field==="referenceScope") openReferenceScope();
            }
            else if (b.dataset.action === "generate-all") await generateAll();
            else if (action === "reshoot-preview" || action === "reshoot-verify") await previewReshoot(action==='reshoot-verify');
            else if (action === "reshoot-submit") await submitReshoot();
            else if (action === "generate-selected") await generateAll({scope:'selected'});
            else if (action === "generate-ungenerated") await generateAll({scope:'ungenerated'});
            else if (action === "generate-modified") await generateAll({scope:'modified'});
            else if (action === "resume-batch") {
                const batchId = savedBatchId(projectId);
                if (!batchId) { notify("当前项目没有待核对的批次。"); return; }
                if (busy) { showActiveJob(); return; }
                await runBatch(batchId);
            }
            else if (action === "new-batch") {
                const owner = projectId, context = contextToken();
                const previous = savedBatchId(owner);
                if (!previous) return;
                const state = await request("batches/" + encodeURIComponent(previous));
                if (context !== contextToken() || savedBatchId(owner) !== previous) return;
                if (state.items.some(item => ["queued", "running", "unknown"].includes(item.state))) {
                    notify("旧批次还有未确认的任务；不能另起可能重复生成的新批次。"); return;
                }
                if (!confirm("新批次会按当前草稿从第一镜重新生成；原批次及其成片仍保留。确定继续？")) return;
                if (context !== contextToken() || savedBatchId(owner) !== previous) return;
                await generateAll({fresh: true});
            }
            else if (action === "retry-batch") {
                const owner = projectId, context = contextToken();
                const batchId = savedBatchId(owner);
                if (!batchId) return;
                const state = await request("batches/" + encodeURIComponent(batchId));
                if (context !== contextToken() || savedBatchId(owner) !== batchId || state.project_id !== owner) return;
                const row = state.items?.[state.next_index];
                if (!row?.retry_available) { notify("旧尝试仍未确定可弃用；没有重复提交。"); return; }
                const cursor = batchAttemptCursor(batchId, state, row);
                if (!confirm("仅重试本镜，已完成镜头不会重算。旧回执保留；若另一 Core 仍在生成，可能产生重复作品。确定已停止旧任务并弃用这次尝试？")) return;
                if (context !== contextToken() || savedBatchId(owner) !== batchId) return;
                const result = await request("batches/" + encodeURIComponent(batchId) + "/retry",
                    {confirm_abandoned:true, expected_cursor:cursor});
                if (cursor) {
                    const next = result.cursor;
                    if (!next || typeof next.request_id !== 'string' || !next.request_id ||
                        next.request_id === cursor.request_id || !Array.isArray(result.previous_request_ids) ||
                        result.previous_request_ids.at(-1) !== cursor.request_id ||
                        stableJSON(next) !== stableJSON({...cursor, request_id:next.request_id, attempt:cursor.attempt+1})) {
                        throw Error("重试回执与原尝试不符，未提交新任务。");
                    }
                }
                if (context === contextToken() && savedBatchId(owner) === batchId) await runBatch(batchId, cursor ? result.cursor : undefined);
            }
            else if (["check", "prompts"].includes(b.dataset.action)) await compile();
            else if (b.dataset.openProject) {
                if (!confirm("载入将替换本页草稿。未保存内容可先导出项目，是否继续？")) return;
                const sourceDialog=b.closest?.('dialog');
                const ticket = beginProjectLoad();
                const p = await loadProject(b.dataset.openProject);
                if (!acceptProjectLoad(ticket)) return;
                switchProject(p, ticket);
                if (!pendingProjectSwitch) sourceDialog?.close();
            } else if (action === 'backup-export' || action === 'backup-continue') {
                const pending = pendingProjectSwitch;
                if (!pending || !acceptProjectLoad(pending.ticket)) { pendingProjectSwitch=null; notify('当前草稿或载入目标已变化，请重新打开或导入项目。'); return; }
                if (action === 'backup-export') {
                    downloadBytes('director-unsaved-backup.project.json', pending.ticket.snapshot);
                    pending.exported = true; showBackupRecovery();
                } else if (pending.exported && confirm('请确认备份文件已经保存到电脑。继续将替换本页草稿，浏览器本地备份仍不可用。是否继续？')) {
                    if (acceptProjectLoad(pending.ticket)) finishProjectSwitch(pending.p, pending.note);
                }
            } else if (b.dataset.reconnectAsset) {
                reconnectId = b.dataset.reconnectAsset;
                reconnectTarget = { id: reconnectId, context: contextToken(), project: envelope() };
                reconnectPicker.value = ""; reconnectPicker.click();
            }
            else if(action === 'abandon-request'){
                const review=pendingRequestReview;
                if(!review||review.context!==contextToken())throw Error('项目已切换，请重新核对原请求。');
                if(!confirm('原任务可能已经在 Core 运行。放弃后再次生成可能产生重复任务和额外耗时；本操作不会取消原任务。确认已核对并放弃本页重试身份？'))return;
                pendingRequests.delete(review.key);storageRemove('sessionStorage',review.key);pendingRequestReview=null;
                $('[data-dialog]').close();notify('已显式放弃原重试身份，没有提交或取消任务；需要新任务时请再次点击生成。');
            }
            else if (action === "save" || action === "copy") await save(action === "copy");
            else if (action === "job-status") { showActiveJob(); stopWatchingJob?.refresh?.(); }
            else if (action === "cancel-upload") {
                if (activeUpload) activeUpload.abort();
                else uploadNotice("当前没有正在上传的素材。", false);
            }
            else if (action === "cancel-job") {
                if (!activeJobId) { notify("当前没有可取消的导演台任务。"); return; }
                const id = activeJobId;
                const watcher = stopWatchingJob;
                let result;
                try { result = await request("jobs/" + encodeURIComponent(id) + "/cancel", {}); }
                catch (error) {
                    if (activeJobId === id && stopWatchingJob === watcher) notify('取消请求未确认；保留任务身份并继续跟踪，可核对后重试：' + error.message);
                    return;
                }
                if (activeJobId !== id || stopWatchingJob !== watcher) return;
                if (result.deleted_from_queue && result.receipt_recorded === undefined) {
                    // Old Core did not expose a cancellation receipt for queue deletes.
                    stopWatchingJob?.();
                    activeJobId = null;
                    forgetJob(id);
                    notify("已从队列移除当前任务；不会影响其他队列任务。");
                } else if (result.deleted_from_queue || result.interrupted) {
                    notify("已送出取消请求；保留任务身份，等待 Core 返回终态。");
                } else notify("未确认取消成功；保留任务身份并继续核对状态。");
            }
            else if (action === "open") await openList();
            else if (action === "capabilities") await showCapabilities();
            else if (action === "d3-preflight") await showD3Preflight();
            else if (action === "d3-compile") await compileD3();
            else if (b.dataset.d3Handoff) await handoffD3(b.dataset.d3Handoff, b.dataset.d3File);
            else if (b.dataset.d3Package) await packageD3(b.dataset.d3Package);
            else if (action === "project") download("director.project.json", envelope());
            else if (action === "workflow" || action === "api") await exportGraph(action);
            else if (action === "split-workflow") await exportEditableSplit();
            else if (action === "import") { importer.value = ""; importer.click(); }
            else if (action === "original") downloadBytes(importFile.name, importFile.bytes);
            else if (action === "shot-cast") openCast();
            else if (action === "reference-scope") openReferenceScope();
            else if (action === "reconnect") showDialog("按文件内容重连素材", `<p>先选本项目的原素材，再选择一个文件。改名或移到别处不影响原件核对；同名但内容不同会单独提示。不会覆盖旧文件，可撤销。</p><div class="o-grid">${[...ctx.assets().values()].map(a => `<button data-reconnect-asset="${a.id}">${esc(a.name)} · ${a.id.slice(0,8)}${a.missing?' · 缺失':''}</button>`).join("")}</div>`);
        } catch (error) { notify(error.message); if (error.data?.report) showDialog("导出未完成 · 可以修正后重试", `<pre>${esc(JSON.stringify(error.data.report.errors, null, 2))}</pre>`); }
    }, true);
    const reconnectPicker = document.createElement("input"); reconnectPicker.type = "file"; reconnectPicker.accept = "image/*,video/*,audio/*"; reconnectPicker.hidden = true; ctx.root.append(reconnectPicker);
    reconnectPicker.onchange = async () => {
        const target = reconnectTarget;
        try {
            if (!target || target.context !== contextToken()) { notify("项目已切换，未上传或重连素材。"); return; }
            const stillCurrent = () => target === reconnectTarget && target.context === contextToken() &&
                stableJSON(target.project) === stableJSON(envelope());
            if(!stillCurrent()) throw Error("项目草稿已变更，请重新选择原素材。");
            const old = ctx.assets().get(target.id);
            if (!old) throw Error("原素材已不在当前项目，请重新选择。");
            const next = await upload(reconnectPicker.files[0]);
            if (!stillCurrent()) { notify("项目或重连目标已切换；已上传素材未绑定，当前项目保持不变。"); return; }
            if (old.kind && old.kind !== next.kind) throw Error("重连须同一种媒体；本次新上传仍在服务端，不覆盖原资产");
            const check = await request("assets/reconnect/inspect", {project:target.project,old_id:target.id,
                uploaded:{id:next.id,sha256:next.sha256,size:next.size}});
            if (!stillCurrent()) throw Error("项目草稿已变更；未写入新的素材引用。");
            if (check.project_id !== target.project.id || check.old_id !== target.id || check.new_id !== next.id ||
                check.new?.sha256 !== next.sha256 || !["exact","different","legacy_unverified"].includes(check.relation))
                throw Error("原件核对回执与所选文件不一致；未重连。");
            if (check.relation !== "exact") {
                const summary = val => `${val.name || '未命名'} · ${val.size ?? '未知'} 字节 · SHA ${val.sha256 || '无记录'}`;
                const heading = check.relation === "different" ?
                    (check.matching_name ? "名称相同，文件内容不同。" : "文件内容不同，不是原件。") : "旧工程没有可核对的原件 SHA。";
                if (!confirm(`${heading}\n原素材：${summary(check.old)}\n所选素材：${summary(check.new)}\n替换后请重新核对受影响镜头；旧审片不会证明这份新素材。确定替换？`)) return;
            }
            if(!stillCurrent()) throw Error("项目草稿已变更；未写入新的素材引用。");
            ctx.checkpoint(); const doc = ctx.doc();
            ctx.assets().set(next.id, next);
            const remap = ids => ids.map(a => a === target.id ? next.id : a);
            const shared = doc.sharedRefs.includes(target.id);
            doc.sharedRefs = remap(doc.sharedRefs);
            for (const row of doc.referenceScope || []) if(row.asset_id===target.id) row.asset_id=next.id;
            let audioRangeNeedsReview = false;
            for (const s of doc.shots) {
                const before = stableJSON(s), audioReplaced = s.audio === target.id;
                for (const key of ["first", "last", "audio", "selected"]) if (s[key] === target.id) s[key] = next.id;
                for (const key of ["refs", "tray"]) s[key] = remap(s[key] || []);
                for(const c of s.castBindings||[])for(const key of Object.keys(castFields))if(c[key]===target.id)c[key]=next.id;
                remapMiddleAsset(s,target.id,next.id);
                remapControlAsset(s,target.id,next.id);
                if (audioReplaced && s.end > next.duration && check.relation !== "exact") audioRangeNeedsReview = true;
                if (shared || before !== stableJSON(s)) s.rev = (s.rev || 0) + 1;
            }
            ctx.remapCreationAsset?.(target.id,next.id);
            // Keep the old library identity too: undo restores its references, not filesystem bytes.
            ctx.render(); draft(); $("[data-dialog]").close();
            notify(check.relation === "exact" ? "已按 SHA 找回原件，参考与声音时间保持不变；可撤销。" :
                ("已替换为新素材；旧成片不覆盖，请重新核对受影响镜头。" +
                 (audioRangeNeedsReview ? "原音频区间已保留，但超过新文件时长，请在声音设置里调整。" : "")));
        } catch (error) { notify(error.message); }
        finally { if (reconnectTarget === target) reconnectTarget = null; }
    };
    const embedded = !!window.parent && window.parent !== window;
    let nodeReady = null;
    async function startupProject(owner) {
        if (!document.body?.append) return loadProject(owner);
        const panel=document.createElement('section'), text=document.createElement('p');
        const retry=document.createElement('button'), cancel=document.createElement('button');
        panel.className='t8-opening-project';
        text.setAttribute('role','status');
        retry.textContent='重新读取';cancel.textContent='停止等待，返回编辑';
        panel.append(text,retry,cancel);document.body.append(panel);
        let controller, action;
        try {
            do {
                action=null;controller=new AbortController();
                retry.onclick=()=>{action='retry';controller.abort();};
                cancel.onclick=()=>{action='cancel';controller.abort();};
                text.textContent='正在打开项目 '+owner+' …';
                try {
                    const result = await loadProject(owner,controller.signal);
                    if (!action) return result;
                } catch(error) { if (!action) throw error; }
            } while (action==='retry');
            throw Error('已停止等待，未覆盖原项目。');
        } finally {panel.remove();}
    }
    const restore = async () => {
        let recoveredDraft = false;
        const pending = pendingJob();
        // Lock before any asynchronous project loading, not only after polling starts.
        if (pending) busy = true;
        try {
            await scopeReady;
            const specific = new URL(location.href).searchParams.get("project_id");
            const local = scopeFallbackDraft || recoveryRead(draftKey);
            if (local && storageRead('localStorage',draftKey) !== local) markProtection(true);
            scopeFallbackDraft = null;
            const last = storageRead('localStorage','t8director.lastProject');
            if (specific) {
                let localProject = null;
                try { localProject = local && JSON.parse(local); } catch { /* Preserve corrupt bytes below. */ }
                if (localProject?.id === specific) {
                    hydrate(localProject); recoveredDraft = true;
                    $("[data-save]").textContent = `本地恢复副本 · 基于版本 ${revision} · 未核对服务端`;
                    notify("已恢复本项目的本地副本（可能包含未保存编辑）；尚未核对服务端最新内容，保存时会检查版本冲突。");
                } else {
                    // A different URL must not silently destroy the previous tab draft.
                    if (local) localStorage.setItem(draftKey + ":backup:" + (localProject?.id || "unreadable"), local);
                    hydrate(await startupProject(specific));
                    markProtection(!recoveryWrite(draftKey, JSON.stringify(envelope())));
                }
            }
            else if (local) {
                hydrate(JSON.parse(local)); recoveredDraft = true;
                $("[data-save]").textContent = `本地恢复副本 · 基于版本 ${revision} · 未核对服务端`;
                notify("已恢复本标签的本地副本（可能包含未保存编辑）；尚未核对服务端最新内容，保存时会检查版本冲突。");
            }
            else if (last) { hydrate(await startupProject(last)); notify("已从服务端恢复项目与素材，不需要重传。"); }
            else draft();
        } catch (error) { notify("自动恢复未完成，请用打开项目或导入备份：" + error.message); }
        finally {ctx.root.inert=false;}
        // The parent may reply later with an older saved node snapshot.
        if (embedded) nodeReady = {ticket:beginProjectLoad(), recoveredDraft};
        parent.postMessage({ type: "t8-director:ready" }, location.origin);
        refreshBatchButton().catch(error => notify("批次读取失败；没有自动提交：" + error.message));
        if (pending) {
            // Resume only status polling.  A refresh must never call /generate again.
            setTimeout(() => watchJob(pending.prompt_id, pending.recipe, pending.shot_id, pending.project_id).catch(error => notify("任务恢复失败，但不会重复提交：" + error.message)).finally(() => { busy = false; refreshBatchButton().catch(() => {}); }), 0);
        }
    };
    window.addEventListener("message", event => {
        if (event.origin !== location.origin || event.source !== parent || event.data?.type !== "t8-director:init") return;
        try {
            const p = event.data.project;
            const note = "已恢复当前节点项目快照，保存前会核对服务端版本。";
            if (embedded) {
                const ready = nodeReady;
                nodeReady = null;
                if (!ready || !acceptProjectLoad(ready.ticket)) return;
                if (ready.recoveredDraft) {
                    if (stableJSON(p) === stableJSON(envelope())) return;
                    if (!confirm("节点快照与本标签恢复的草稿不同。确定备份当前草稿并载入节点快照吗？取消将继续编辑本地草稿。")) return;
                    switchProject(p, ready.ticket, note);
                    return;
                }
            }
            hydrate(p); draft(); notify(note);
        }
        catch (error) { notify("节点快照未载入，原JSON保留：" + error.message); }
    });
    const checkedCanvas = () => latest && latestSnapshot === JSON.stringify(envelope()) ? latest.shots?.find(shot=>shot.id===ctx.current())?.canvas : null;
    async function refreshControlCanvas(){
        const project=envelope(),epoch=projectEpoch,snapshot=JSON.stringify(project),sequence=++compileRequest;
        const report=await request('compile',{project,shot_id:project.current});
        if(epoch!==projectEpoch||sequence!==compileRequest||snapshot!==JSON.stringify(envelope()))return null;
        const canvas=report.shots?.find(row=>row.id===project.current)?.canvas;
        if(!Number.isInteger(canvas?.width)||!Number.isInteger(canvas?.height)||canvas.width<=0||canvas.height<=0)throw Error('服务端未返回有效画布，暂用比例示意；请重新预检。');
        latest=report;latestSnapshot=snapshot;ctx.refreshSummary?.();return canvas;
    }
    return { draft, draftProtected:()=>!unsafeDraft, setEditorUnsafe:failed=>{unsafeEditor=failed;reportActivity();}, upload, restore, envelope, editorRecovery, compile, loadModels, takePreview, showVersion, configurationEvidence, showExternalTake, taskSnapshot, prepareFilm, filmRepairNotes, filmRhythm, filmMix, filmDialogue, prepareComparison, prepareFrame, extractFrame, prepareTransition, prepareBundle, buildBundle, uploadBundle, applyBundle, lastBundleImport, startFilmExport, filmExportStatus, filmLut, prepareFilmCaptions, filmCaptionStatus, reopenFilmCaptionDraft, importFilmSpeechTrack, captionASR, maskAuthor, referenceBoards, contextToken, checkedCanvas, refreshControlCanvas, cancelUpload: () => activeUpload?.abort() };
}
