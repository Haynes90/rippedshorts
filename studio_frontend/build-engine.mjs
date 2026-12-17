import{createRequire}from'node:module';import{mkdirSync,writeFileSync,readFileSync}from'node:fs';import{resolve}from'node:path';
const require=createRequire(import.meta.url),esbuild=require('esbuild');
const topbar={name:'host-export-policy',setup(build){build.onResolve({filter:/^\.\/editor\/EditorTopbar$/},args=>args.importer.endsWith('/StudioEditor.tsx')||args.importer.endsWith('\\StudioEditor.tsx')?{path:new URL('./engine-topbar.tsx',import.meta.url).pathname.replace(/^\/([A-Z]:)/,'$1')}:undefined)}};

const scopeAdapter={name:'host-editor-scope',setup(build){
 build.onResolve({filter:/^\.\/editor\/EditorStage$/},args=>args.importer.endsWith('StudioEditor.tsx')?{path:resolve('engine-stage.tsx')}:undefined);
 build.onResolve({filter:/^ripped-framing-control$/},()=>({path:resolve('engine-framing.tsx')}));
 build.onResolve({filter:/^\.\/editor\/TimelineStrip$/},args=>args.importer.endsWith('StudioEditor.tsx')?{path:resolve('engine-timeline.tsx')}:undefined);
 build.onLoad({filter:/useEditorPlayback\.ts$/},async args=>{let text=readFileSync(args.path,'utf8');const initial='useState<EditorPreviewMode | null>(null)';if(!text.includes(initial))throw Error('Original playback initialization changed');text=text.replace(initial,"useState<EditorPreviewMode | null>(window.RippedEngineConfig.sourceAvailable&&!window.RippedEngineConfig.readonly&&!window.RippedEngineConfig.frozen?'source':null)");const boundary='const showPreview = useCallback((next: EditorPreviewMode) => {';if(!text.includes(boundary))throw Error('Original playback boundary changed');text=text.replace('[clearPreviewStall, previewJob])','[clearPreviewStall, previewJob, preparePreview])');text=text.replace(boundary,boundary+`
    if(next==='source'&&window.RippedEngineConfig.sourceAvailable===false){void preparePreview(false).then(()=>{if(window.RippedEngineConfig.sourceAvailable)showPreview('source')});return}
`);return{contents:text,loader:'ts'}});
 build.onLoad({filter:/useSourcePreview\.ts$/},async args=>{let text=readFileSync(args.path,'utf8');const guard='const prepare = useCallback(async (automatic = false) => {';if(!text.includes(guard))throw Error('Original source preparation changed');text=text.replace(guard,guard+`
    if(latest.current.status==='completed'&&window.RippedEngineConfig.sourceAvailable===false){latest.current={status:'idle'};triedAutomatic.current=false}
`);return{contents:text,loader:'ts'}});
 build.onLoad({filter:/StudioEditor\.tsx$/},async args=>{let text=readFileSync(args.path,'utf8');if(!text.includes('editableTimeline={!playback.showingExport}'))throw Error('Upstream editorial boundary changed');text=text.replace('editableTimeline={!playback.showingExport}','editableTimeline={false}');const cover='<ExportCover key={currentJob.job_id}';if(!text.includes(cover))throw Error('Original cover lifecycle changed');text=text.replace(cover,cover+' sourcePreview={playback.sourcePreview} onPrepareSource={playback.preparePreview}');return{contents:text,loader:'tsx'}});
 build.onLoad({filter:/ExportCover\.tsx$/},async args=>{
  let text=readFileSync(args.path,'utf8');
  const form='{!pending && (\n      <div className="studio-cover-form">';
  const recipe='<div className="studio-cover-field">\n          <span className="studio-cover-field-label">{t(\'封面风格\')}</span>';
  if(!text.includes(form)||!text.includes('currentTime, onCoverChanged }: Props)')||!text.includes('useState<CoverDesign>')||!text.includes(recipe))throw Error('Original cover preview/form/layout boundary changed');
  text=text.replace('type Props = {','type Props = {rippedSourceReady?:boolean;').replace('currentTime, onCoverChanged }: Props)','currentTime, onCoverChanged, rippedSourceReady = true }: Props)');
  text=text.replace('useState<CoverDesign>','useState<CoverDesign & {layout?:\'overlay\'|\'upper_title_band\'}>');
  const hydration="  const variantId = variant?.id";
  const apply="      if (!active) return\n      setSavedTitle";
  const lifetime="  }, [projectId, clip, platform, variantId, version])";
  const action="loading={pending} disabled={pending} onClick={() => void generate()}";
  if(!text.includes(hydration)||!text.includes(apply)||!text.includes(lifetime)||!text.includes(action))throw Error('Original cover metadata hydration boundary changed');
  text=text.replace(hydration,"  const [rippedMetadataReady,setRippedMetadataReady]=useState(false),[rippedMetadataFailed,setRippedMetadataFailed]=useState(false),[rippedMetadataEpoch,setRippedMetadataEpoch]=useState(0)\n"+hydration);
  text=text.replace('    let active = true','    let active = true;setRippedMetadataReady(false);setRippedMetadataFailed(false)');
  text=text.replace(apply,"      if (!active) return\n      if(!view){setRippedMetadataFailed(true);setError('Thumbnail settings could not be loaded. Your existing video and artwork are preserved.');return}\n      setRippedMetadataReady(true)\n      setSavedTitle");
  text=text.replace(lifetime,'  }, [projectId, clip, platform, variantId, version, rippedMetadataEpoch])');
  if(!text.includes('  const generate = async () => {'))throw Error('Original cover generation boundary changed');
  text=text.replace('  const generate = async () => {','  const generate = async () => {\n    if(!rippedSourceReady||!rippedMetadataReady)return');
  text=text.replace(action,"loading={pending} disabled={pending||!rippedSourceReady||!rippedMetadataReady} onClick={() => {if(rippedSourceReady&&rippedMetadataReady)void generate()}}");
  const errors='{error && <p className="studio-error" role="alert">{error}</p>}';
  if(!text.includes(errors))throw Error('Original cover error boundary changed');
  text=text.replace(errors,"{rippedMetadataFailed&&<button type=\"button\" onClick={()=>{setError('');setRippedMetadataEpoch(value=>value+1)}}>Try thumbnail settings again</button>}"+errors);

  const choose=`<label>Thumbnail layout<select aria-label="Thumbnail layout" value={design.layout||'overlay'} onChange={event=>setDesign({...design,layout:event.target.value==='upper_title_band'?'upper_title_band':'overlay'})}><option value="overlay">Title over photo</option><option value="upper_title_band">Title above photo</option></select></label>{design.layout==='upper_title_band'&&<p>The headline sits above the footage.</p>}`;
  text=text.replace(form,'{!pending && rippedSourceReady && rippedMetadataReady && (\n      <div className="studio-cover-form">'+choose);
  const begin=text.indexOf(recipe),finish=text.indexOf('\n        </div>',text.indexOf('{COVER_RECIPES.map',begin))+'\n        </div>'.length;
  if(begin<0||finish<=begin)throw Error('Original cover recipes changed');
  text=text.slice(0,begin)+"{(design.layout||'overlay')==='overlay'&&("+text.slice(begin,finish)+')}'+text.slice(finish);
  return {contents:text,loader:'tsx'}
 });
 build.onLoad({filter:/EditorInspector\.tsx$/},async args=>{let text=readFileSync(args.path,'utf8');const marker='<div className="studio-wb-inspector-body">';if(!text.includes(marker))throw Error('Upstream inspector boundary changed');text="import FramingMode from 'ripped-framing-control'\n"+text.replace(marker,marker+"{tab==='frame'&&<FramingMode draft={draft} patch={patch}/>}");text=text.replace("{ value: 'original', label: t('原画幅') }","{ value: 'original', label: t('原画幅'), disabled: true }").replace("{ value: 'landscape', label: '16:9' }","{ value: 'landscape', label: '16:9', disabled: true }").replace("aria-label={t('画面标题')}","aria-label={t('画面标题')} disabled title='On-screen title effects remain deferred; edit the publishing title in clip review'");return{contents:text,loader:'tsx'}})
}};
const result=await esbuild.build({entryPoints:['engine-entry.tsx'],bundle:true,write:false,external:['/api/ripped-shorts/studio/font-*.ttf'],minify:true,format:'iife',target:['es2020'],jsx:'automatic',outdir:'../static/studio',metafile:true,nodePaths:[resolve('node_modules'),...(process.env.NODE_PATH||'').split(process.platform==='win32'?';':':').filter(Boolean)],plugins:[topbar,scopeAdapter,{name:'host-component-boundaries',setup(build){build.onResolve({filter:/^\.\/ExportCover$/},args=>args.importer.endsWith('StudioEditor.tsx')?{path:new URL('./engine-cover.tsx',import.meta.url).pathname.replace(/^\/([A-Z]:)/,'$1')}:undefined);build.onResolve({filter:/^\.\.\/captionAppearance$/},args=>args.importer.endsWith('EditorStage.tsx')?{path:new URL('./engine-caption-preview.ts',import.meta.url).pathname.replace(/^\/([A-Z]:)/,'$1')}:undefined)}} ,{name:'disabled-template-previews',setup(build){build.onResolve({filter:/\\?url$/},args=>({path:args.path,namespace:'disabled-template-preview'}));build.onLoad({filter:/.*/,namespace:'disabled-template-preview'},()=>({contents:'export default '+JSON.stringify(''),loader:'js'}))}}],loader:{'.webp':'dataurl'},define:{'process.env.NODE_ENV':'"production"'}});
const forbidden=['posthog','@tauri','features/publish/','connectorsApi','uploadPost'];
for(const name of Object.keys(result.metafile.inputs))if(forbidden.some(x=>name.includes(x)))throw Error('Excluded application dependency: '+name);
mkdirSync('../static/studio',{recursive:true});mkdirSync('../.engine-build',{recursive:true});for(const output of result.outputFiles){const destination=output.path.replace('engine-entry.','engine.');if(process.argv.includes('--check')){if(!readFileSync(destination).equals(output.contents))throw Error('Engine build drift: '+destination)}else writeFileSync(destination,output.contents)}
const notices=readFileSync('THIRD_PARTY_LICENSES.txt'),noticesPath='../static/studio/THIRD_PARTY_LICENSES.txt';if(process.argv.includes('--check')){if(!readFileSync(noticesPath).equals(notices))throw Error('Engine license drift')}else writeFileSync(noticesPath,notices);
writeFileSync('../.engine-build/metafile.json',JSON.stringify(result.metafile));console.log(JSON.stringify({files:result.outputFiles.map(x=>({name:x.path,bytes:x.contents.length})),modules:Object.keys(result.metafile.inputs).length,forbidden_dependencies:0}));
