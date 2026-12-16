export type TemplateCatalogItem={id:string;name:{en:string;zh:string};desc:{en:string;zh:string};[key:string]:any}
export const useTemplateCatalog=()=>({items:[] as TemplateCatalogItem[],installed:[] as TemplateCatalogItem[]})
export const resolveLocalizedCopy=(copy:{en?:string;zh?:string}|undefined,_locale?:string,fallback='')=>copy?.en||copy?.zh||fallback
export const resolveTemplateAssetUrl=(_value:unknown)=>''
export const installRemoteTemplate=async(..._args:unknown[]):Promise<never>=>{throw Error('Remote installers are disabled')}
