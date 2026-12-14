import type { CaptionAppearance } from './upstream/captionAppearance'
export interface Settings {mode:'auto'|'single'|'active'|'blurred';speaker:string;captions:boolean;style:Required<CaptionAppearance>;engine?:string;manual_crop?:number;caption_overrides?:Record<string,string>}
export interface Cover {frame_time:number;title_text:string;style:'plain'|'impact'|'card'}
export interface Cue {id:string;start:number;end:number;text:string;original:string}
export interface Draft {id:string;revision:number;updated_at:string;scenes:{id:string;start:number;end:number}[];settings:Settings;cover:Cover}
export interface EditorData {version:1;points:{start:number;crop_x:number;mode:string}[];caption_positions:Record<string,number>;asset_id:string;media_revision:string;edit_version:number;title:string;duration:number;start:number;end:number;format:string;frozen:boolean;readonly:boolean;settings:Settings;cues:Cue[];media_url:string;source_url:string|null;cover_url:string|null;cover_ready:boolean;cover_allowed:boolean;cover:Cover;message:string}
