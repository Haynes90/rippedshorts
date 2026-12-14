import {createRequire} from 'node:module';import{readFileSync,writeFileSync,mkdirSync}from'node:fs';import{resolve}from'node:path';
const require=createRequire(import.meta.url);const esbuild=require('esbuild');
const result=await esbuild.build({entryPoints:['StudioEditor.tsx'],bundle:true,write:false,minify:true,format:'iife',target:['es2020'],jsx:'automatic',outdir:'../static/studio',legalComments:'inline',define:{'process.env.NODE_ENV':'"production"'}});
mkdirSync('../static/studio',{recursive:true});
for(const output of result.outputFiles){const path=output.path.replace('StudioEditor.','studio.');if(process.argv.includes('--check')){if(!readFileSync(path).equals(output.contents))throw Error('Studio bundle drift: '+path)}else writeFileSync(path,output.contents)}
const notices=readFileSync('THIRD_PARTY_LICENSES.txt');const noticesPath='../static/studio/THIRD_PARTY_LICENSES.txt';if(process.argv.includes('--check')){if(!readFileSync(noticesPath).equals(notices))throw Error('Studio license drift')}else writeFileSync(noticesPath,notices);
console.log('Pinned Studio editor bundle '+(process.argv.includes('--check')?'verified':'built'));
