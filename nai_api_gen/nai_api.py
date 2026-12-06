import os
from io import BytesIO
from zipfile import ZipFile
from PIL import Image 

import hashlib
import math
import re
import base64
import time
import requests
import random
import json

USE_MSGPACK = True
try:
    import msgpack
except:
    print("Could not import msgpack, NAI API Preview Streaming Disabled.")
    USE_MSGPACK = False


NAIv1 = "nai-diffusion"
NAIv1c = "safe-diffusion"
NAIv1f = "nai-diffusion-furry"
NAIv2 = "nai-diffusion-2"
NAIv3 = "nai-diffusion-3"
NAIv3f = "nai-diffusion-furry-3"
NAIv4cp = "nai-diffusion-4-curated-preview"
NAIv45cp = "nai-diffusion-4-5-curated"
NAIv4f = "nai-diffusion-4-full"
NAIv4 = "nai-diffusion-4-full"
NAIv45 = "nai-diffusion-4-5-full"
NAIv5 = "nai-diffusion-5-full"
NAIv5cp = "nai-diffusion-5-curated"
NAIv5m = "nai-diffusion-5-full-medium"

NAI_IMAGE_URL = 'https://image.novelai.net/ai/generate-image'
NAI_AUGMENT_URL = 'https://image.novelai.net/ai/augment-image'
NAI_STREAM_URL = 'https://image.novelai.net/ai/generate-image-stream'

nai_models = [NAIv5,NAIv5m,NAIv5cp,NAIv45,NAIv4f,NAIv45cp,NAIv4cp,NAIv3,NAIv3f]

NAI_SAMPLERS = ["k_euler","k_euler_ancestral","k_dpmpp_2s_ancestral","k_dpmpp_2m","ddim","k_dpmpp_sde","k_dpmpp_2m_sde"]
noise_schedules = ["exponential","polyexponential","karras","native"]
augment_modes = ["colorize","emotion","lineart","sketch","declutter","bg-removal"]
augment_emotions = ['neutral', 'happy', 'sad', 'angry', 'scared', 'surprised', 'tired', 'excited', 'nervous', 'thinking', 'confused', 'shy', 'disgusted', 'smug', 'bored', 'laughing', 'irritated', 'aroused', 'embarrassed', 'worried', 'love', 'determined', 'hurt', 'playful']

noise_schedule_selections = ["recommended","exponential","polyexponential","karras","native"]

reference_captions_v5 = ["style","character","character&style","character&style_anyoutfit","character_mainoutfit","costume"]

nai_text_tag = ' Text:'

qualPresets = {
    NAIv2: 'very aesthetic, best quality, absurdres',
    NAIv3: 'best quality, amazing quality, very aesthetic, absurdres',
    NAIv3f: '{best quality}, {amazing quality}',
    NAIv4: 'no text, best quality, very aesthetic, absurdres',
    NAIv4cp: 'rating:general, best quality, very aesthetic, absurdres',
    NAIv45: 'very aesthetic, masterpiece, no text',
    NAIv45cp: 'masterpiece, no text, -0.8::feet::, rating:general',
    NAIv5: 'very aesthetic, masterpiece, no text',
    NAIv5cp: 'masterpiece, no text, -0.8::feet::, rating:general',
}

v2uc = 'lowres, bad, text, error, missing, extra, fewer, cropped, jpeg artifacts, worst quality, bad quality, watermark, displeasing, unfinished, chromatic aberration, scan, scan artifacts'

v3uc = 'lowres, {bad}, error, fewer, extra, missing, worst quality, jpeg artifacts, bad quality, watermark, unfinished, displeasing, chromatic aberration, signature, extra digits, artistic error, username, scan, [abstract]'
v3ucL = 'lowres, jpeg artifacts, worst quality, watermark, blurry, very displeasing'
v3ucHu = 'lowres, {bad}, error, fewer, extra, missing, worst quality, jpeg artifacts, bad quality, watermark, unfinished, displeasing, chromatic aberration, signature, extra digits, artistic error, username, scan, [abstract], bad anatomy, bad hands, @_@, mismatched pupils, heart-shaped pupils, glowing eyes'

v3fuc = '{{worst quality}}, [displeasing], {unusual pupils}, guide lines, {{unfinished}}, {bad}, url, artist name, {{tall image}}, mosaic, {sketch page}, comic panel, impact (font), [dated], {logo}, ych, {what}, {where is your god now}, {distorted text}, repeated text, {floating head}, {1994}, {widescreen}, absolutely everyone, sequence, {compression artifacts}, hard translated, {cropped}, {commissioner name}, unknown text, high contrast'
v3fucL = '{worst quality}, guide lines, unfinished, bad, url, tall image, widescreen, compression artifacts, unknown text'

v4cpuc = 'blurry, lowres, error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, logo, dated, signature, multiple views, gigantic breasts, white blank page, blank page'
v4cpucL = 'blurry, lowres, error, worst quality, bad quality, jpeg artifacts, very displeasing, logo, dated, signature, white blank page, blank page'

v4uc = 'blurry, lowres, error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, multiple views, logo, too many watermarks, white blank page, blank page'
v4ucL = 'blurry, lowres, error, worst quality, bad quality, jpeg artifacts, very displeasing, white blank page, blank page'


v45cpuc = 'blurry, lowres, upscaled, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, halftone, multiple views, logo, too many watermarks, negative space, blank page'
v45cpucL = 'blurry, lowres, upscaled, artistic error, scan artifacts, jpeg artifacts, logo, too many watermarks, negative space, blank page'
v45cpucHu = 'blurry, lowres, upscaled, artistic error, film grain, scan artifacts, bad anatomy, bad hands, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, halftone, multiple views, logo, too many watermarks, @_@, mismatched pupils, glowing eyes, negative space, blank page'

v45uc = 'lowres, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, dithering, halftone, screentone, multiple views, logo, too many watermarks, negative space, blank page'

v45ucL = 'lowres, artistic error, scan artifacts, worst quality, bad quality, jpeg artifacts, multiple views, very displeasing, too many watermarks, negative space, blank page'

v5ucL = 'lowres, bad hands, bad anatomy, artistic error, sepia, white haze, worst quality, very displeasing, jpeg artifacts, 0::ai-generated::'

v45ucHu = 'lowres, artistic error, film grain, scan artifacts, worst quality, bad quality, jpeg artifacts, very displeasing, chromatic aberration, dithering, halftone, screentone, multiple views, logo, too many watermarks, negative space, blank page, @_@, mismatched pupils, glowing eyes, bad anatomy'

v45ucFu = '{worst quality}, distracting watermark, unfinished, bad quality, {widescreen}, upscale, {sequence}, {{grandfathered content}}, blurred foreground, chromatic aberration, sketch, everyone, [sketch background], simple, [flat colors], ych (character), outline, multiple scenes, [[horror (theme)]], comic'

ucPresets = {
    NAIv2: [v2uc,v3ucL],
    NAIv3: [v3uc,v3ucL,v3ucHu],
    NAIv3f: [v3fuc,v3fucL],
    NAIv4: [v4uc,v4ucL],
    NAIv4cp: [v4cpuc,v4cpucL],
    NAIv45: [v45uc,v45ucL,v45ucFu,v45ucHu],
    NAIv45cp: [v45cpuc,v45cpucL,v45cpucHu],
    NAIv5: [v45uc,v5ucL,v45ucFu,v45ucHu],
    NAIv5cp: [v45cpuc,v45cpucL,v45cpucHu],
}



def get_headers(key):
    return {
        'accept': "*/*",
        'accept-language': "en-US,en;q=0.9,ja;q=0.8",   
        'Authorization':"Bearer "+ key,     
        'content-type': "application/json",
    }

TERMINAL_ERRORS = [400,401,403,404,-1]
TERMINAL_ERROR_MESSAGES = ["Error decoding request:","Error verifying request:","doesn't exist"]

#TODO: Move to js file
vibe_processing_js ="""
async function (source){
    var img = new Image;
    img.src = source;
    await img.decode();

	var size = 448;
	var canvas = document.createElement("canvas");
	canvas.width = size;
	canvas.height = size;

	var ctx = canvas.getContext("2d");
	ctx.fillRect(0,0,canvas.width, canvas.height);
    
	width = img.width > img.height ? size : img.width * (size / img.height) ;
	height = img.height > img.width ? size : img.height * (size / img.width) ;
	ctx.drawImage(img, (size - width) / 2, (size - height) / 2, width, height) ;

	return canvas.toDataURL("image/png");
}
"""

cr_processing_js ="""
async function (source){
    if (!source) return "";
    var img = new Image;
    img.src = source;
    await img.decode();
    let cvs = document.createElement("canvas");
    cvs.width = 1024;
    cvs.height = 1536;    
    
    let ratio = img.width / img.height;
    
    if(Math.abs(1536 / 1024 - ratio) < Math.abs(cvs.width / cvs.height - ratio)) {    
        cvs.width = 1536;
        cvs.height = 1024;    
    }
    if(Math.abs(1 - ratio) < Math.abs(cvs.width / cvs.height - ratio)) {    
        cvs.width = 1472;
        cvs.height = 1472;    
    }
    
    let width = ratio > cvs.width / cvs.height ? cvs.width : Math.round(cvs.height * ratio);
    let height = ratio > cvs.width / cvs.height ? Math.round(cvs.width / ratio) : cvs.height;
    
    let ctx = cvs.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, cvs.width, cvs.height);
    ctx.drawImage(img, (cvs.width - width) / 2, (cvs.height - height) / 2, width, height);
	return cvs.toDataURL("image/png").split(",")[1];
}
"""

def get_timeout(timeout, width, height, steps):

    histep = steps > 35
    
    midres = width * height > 768*768
    hires = width * height > 1280*1280
    
    if timeout > 60 : return timeout
    
    if histep and hires: return 95
    if hires: return 75
    
    if timeout > 30 : return timeout
    
    if midres and histep: return 45
    if midres or histep: return 35
    
    return 30

def STREAM(key,parameters, preview_func, attempts = 0, timeout = 120, wait_on_429 = 0, wait_on_429_time = 5, attempt_count = 0):
    if not USE_MSGPACK: return POST(key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time, attempt_count=attempt_count, url = NAI_IMAGE_URL)
    try:
        parameters['parameters']['stream'] = 'msgpack'
        r = requests.post(NAI_STREAM_URL,headers=get_headers(key), json=parameters ,timeout= timeout,stream = True)
        if r.status_code == 200:
            r.message = ""
            r.files = []
            r.retry_count = 0
            content = b''
            def Err(m):
                print (m)
                r.message += m + '\n'
            for chunk in r.iter_content(chunk_size=None):
                content += chunk
                while content:
                    i = int.from_bytes(content[:4],"big")
                    if i == 0 or len(content) < 4 + i: break
                    msg = content[4:i+4]
                    content = content[i+4:]
                    try:
                        dic = msgpack.unpackb(msg)
                        if dic['event_type'] == 'intermediate' and dic['samp_ix'] == 0: 
                            preview_func(dic['image'], dic['step_ix'])       
                        elif dic['event_type'] == 'final': r.files.append(Image.open(BytesIO(dic['image'])))
                        elif dic['event_type'] == 'error': Err(f"Error in NAI Stream: {json.dumps(dic)}")
                        else: Err(f"Unhandled Event in NAI Stream: {json.dumps(dic)}")
                    except Exception as e: Err(f"Error Unpacking NAI Stream: {e}")
                        
            if content: Err(f"Unread content in NAI stream, Length: {len(content)}")
            
            if r.files:
                r.files.reverse()
                return r
            r.status_code = 520
    except Exception as e: r = e
    
    if 'stream' in parameters['parameters']: del parameters['parameters']['stream']
    return CHECK(r, key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time, attempt_count=attempt_count+1,url = NAI_IMAGE_URL)

def POST(key,parameters, attempts = 0, timeout = 120, wait_on_429 = 0, wait_on_429_time = 5, attempt_count = 0, url = NAI_IMAGE_URL):
    try:
        r = requests.post(url,headers=get_headers(key), json=parameters, timeout= timeout) 
    except Exception as e:
        r = e
    return CHECK(r, key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time, attempt_count=attempt_count+1,url = url)

def CHECK(r,key,parameters, attempts = 0, timeout = 120, wait_on_429 = 0, wait_on_429_time = 5, attempt_count = 1, url = NAI_IMAGE_URL):
    if not hasattr(r, 'message'): r.message = ""
    if not hasattr(r, 'files'): r.files = []
    r.retry_count = attempt_count - 1
    if isinstance(r,requests.exceptions.Timeout):
        r.status_code = 408
        r.message = f"Request Timeout."
        if attempt_count > attempts: return r
        print(f"Request Timed Out after {timeout} seconds, Retrying")
        return POST(key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time, attempt_count=attempt_count,url = url)
    elif not hasattr(r,'status_code'): 
        r.status_code = -1
        r.message = 'Unhandled Exception'
        return r
    elif r.status_code != 200:
        if not r.message:
            try: r.message = f"{r.status_code} Error: {json.loads(r.text).get('message')}" 
            except: r.message = f"{r.status_code} Error"
            print(r.message)
        if r.status_code in TERMINAL_ERRORS or any(tem in r.message for tem in TERMINAL_ERROR_MESSAGES): 
            return r
        if r.status_code == 429 and wait_on_429 > 0:
            print(f"Error 429: {r.message}, waiting {wait_on_429}s and retrying.")
            time.sleep(wait_on_429_time)
            wait_on_429 -= wait_on_429_time
            if attempt_count > 1: attempt_count -= 1 # Concurrent Request Failure only counts as a single failure
        elif attempt_count > attempts: return r
        else: 
            print(f"Error {r.status_code}: {r.message}, Retrying")
            time.sleep(attempt_count*2-1)
        return POST(key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time, attempt_count=attempt_count,url = url)
    elif not r.files:
        try:
            with ZipFile(BytesIO(r.content)) as zip_file:
                for fn in zip_file.namelist():
                    r.files.append(Image.open(BytesIO(zip_file.read(fn))))
        except Exception as e:
            print(f"NAI Image Load Failure - Could not read image File")
            e.status_code = -1
            return e
    return r
    
def GPOST( params , attempts = 0, timeout = 120, wait_on_429 = 0, wait_on_429_time = 5,url = NAI_IMAGE_URL):
    import grequests
    rs=[]
    for key, parameters in params:
        rs.append(grequests.post(url,headers=get_headers(key), json=parameters,timeout= timeout))        
    rs = grequests.map(rs, exception_handler = lambda r,e:e)
    
    for ri in range(len(rs)):
        key,parameters = params[ri]
        rs[ri] = CHECK(rs[ri],key, parameters, attempts = attempts, timeout=timeout, wait_on_429=wait_on_429, wait_on_429_time=wait_on_429_time,url = url)
    return rs

def GET(key, attempts = 5, timeout = 30):          
    try:
        r = requests.get('https://image.novelai.net/user/subscription',headers=get_headers(key), timeout= timeout)
        if attempts > 0 and r is not None and r.status_code!= 200 and r.status_code not in TERMINAL_ERRORS:
            print(f"Request failed with error code: {r.status_code}, Retrying")
            return GET(key, attempts = attempts - 1 , timeout=timeout)
        return r
    except requests.exceptions.Timeout as e:
        if attempts > 0: return GET(key, attempts = attempts - 1 , timeout=timeout)
        print(f"Request Timed Out after {timeout} seconds, Retrying")
        return e
    except Exception as e:
        return e

def subscription_status(key):
    return subscription_info(key)[1:]
    
def subscription_info(key):
    if not key: return None,-1,False,0,0
    response = GET(key)
    if response is not None and isinstance(response,requests.exceptions.RequestException):
        print("Subscription Status Check Timed Out, Try Again.")
        return None,408,False,0,0
    if response is None or not hasattr(response,'status_code'):
        print ("Unknown Error", response)
        return None,404,False,0,0
    if response.status_code==200:
        content = response.json()
        active = content['active']
        unlimited = active and content['perks']['unlimitedMaxPriority']
        points = content['trainingStepsLeft']['fixedTrainingStepsLeft']+content['trainingStepsLeft']['purchasedTrainingSteps']
        usage = content['usage']['percent'] if 'usage' in content else 0
        if usage > 0 and content['usage']['isNegative'] == True:
            print(f"NAI API: {usage} Usage Is Negative?")
            usage = 0
        return content, response.status_code, unlimited, points, usage
    else: print (response, response.json())
    return None,response.status_code,False,0,0

def tryfloat(value, default = None):
    try:
        if isinstance(value,str): value = value.strip()
        return float(value)
    except Exception as e:
        #print(f"Invalid Float: {value}")
        return default
        
        
def get_vibe_encoding(key,model,reference_image,params,timeout = 120):
    if isinstance(reference_image, Image.Image):            
        image_byte_array = BytesIO()
        reference_image.save(image_byte_array, format='PNG')
        reference_image = base64.b64encode(image_byte_array.getvalue()).decode("utf-8")
    payload = {'image':reference_image, 'model' : model}
    for k in params.keys(): payload[k] = params[k]
    url = 'https://image.novelai.net/ai/encode-vibe'
    try:
        response = requests.post(url,headers=get_headers(key), json=payload ,timeout= timeout) 
        if response.status_code==200: 
            return base64.b64encode(response.content).decode("utf-8")  
        try: response.message = f"{response.status_code} Error: {json.loads(response.text).get('message')}"
        except: response.message = f"{response.status_code} Error"
        print(response.message)
    except requests.exceptions.RequestException as e:
        print("encode-vibe Timed Out, Try Again Later.")    
    except Exception as e:
        print(f"Could not retrieve Encoding")
        print (e)        
    return None
    
vibe_model_names = {
    NAIv4f:"v4full", 
    NAIv4cp:"v4curated",
    NAIv45:"v4-5full",
}

def create_encoding_file(encoding, model, name = None):
    hash = hashlib.sha256(encoding.encode()).hexdigest()
    if not name: name = f"{hash[:6]}-{hash[-6:]}"
    vmodel = vibe_model_names.get(model, None)
    if not vmodel:
        print("Unknown Encoding Model, Could not import.")
        return None
    file = {
        "identifier": "novelai-vibe-transfer",
        "version": 1,
        "type": "encoding",
        "id": hash,
        "encodings": {
            vmodel: {
                "unknown": {
                    "encoding": encoding,
                    "params": {}
                }
            }
        },
        "name": name,
        "createdAt": int(time.time()),
    }   
    return file


def create_vibe_bundle(vibes):
    file = {
        "identifier": "novelai-vibe-transfer-bundle",
        "version": 1,
        "vibes": vibes or [],
    }
    return file

def create_vibe_file(reference_image, name = None):
    image = None
    if isinstance(reference_image, Image.Image):
        image = reference_image
        image_byte_array = BytesIO()
        reference_image.save(image_byte_array, format='PNG')
        # TODO: Convert Image to known supported format
        reference_image = base64.b64encode(image_byte_array.getvalue()).decode("utf-8")
    hash = hashlib.sha256(reference_image.encode()).hexdigest()
    if image is None:
        image = Image.open(BytesIO(base64.b64decode(reference_image)))
    thumb = ""
    if isinstance(image, Image.Image):        
        image_byte_array = BytesIO()
        image.convert('RGB').resize(( int(image.width // (max(image.size)/256)), int(image.height // (max(image.size)/256)))).save(image_byte_array, format='JPEG')
        thumb = f'data:image/jpeg;base64,{base64.b64encode(image_byte_array.getvalue()).decode("utf-8")}'
        
    if not name: name = f"{hash[:6]}-{hash[-6:]}"
    file = {
        "identifier": "novelai-vibe-transfer",
        "version": 1,
        "type": "image",
        "image": reference_image,
        "id": hash,
        "encodings": { },
        "name": name,
        "thumbnail": thumb,
        "createdAt": int(time.time()),
        # "importInfo": {
            # "model": model,
            # "information_extracted": information_extracted,
            # "strength": strength
        # }
    }
    return file
    
    
    
def get_vibe_preview(vibe_file):
    text = None
    if vibe_file.get('type', None)=='encoding':
        return Image.new("RGBA",(256,256), color = "black")
    
    if 'thumbnail' in vibe_file: 
        text = vibe_file['thumbnail']
        if ',' in text:
            text = text.split(',',1)[1]
    if not text and 'image' in vibe_file:
        text = vibe_file['image']
    
    if text:
        try:
            return Image.open(BytesIO(base64.b64decode(text.encode())))
        except Exception as e:
            print("Error Loading Preview")
            print(e)
        
    return None

def has_encoding(vibe_file,information_extracted,model):
    if model not in vibe_model_names:
        return False
    vmodel = vibe_model_names[model]
    encodings =vibe_file['encodings'].get(vmodel,{})
    params = {'information_extracted':information_extracted}     
    paramkey= f'information_extracted:{information_extracted:.4f}'.rstrip('0').rstrip('.') #Python is FUCKING RETARDED    
    paramkey = hashlib.sha256(paramkey.encode()).hexdigest()
    if paramkey in encodings: return True
    return False
    
def get_encoding(vibe_file,information_extracted,model):
    if model not in vibe_model_names:
        print("Unknown Model, could not get_encoding")
        return None
    vmodel = vibe_model_names[model]
    encodings =vibe_file['encodings'].get(vmodel,{})
    params = {'information_extracted':information_extracted}     
    paramkey= f'information_extracted:{information_extracted:.4f}'.rstrip('0').rstrip('.') #Python is FUCKING RETARDED    
    paramkey = hashlib.sha256(paramkey.encode()).hexdigest()
    return encodings.get(paramkey, {}).get('encoding', None)
    
def get_closest_ie(vibe_file,information_extracted,model, default = 1.0):
    if model not in vibe_model_names:
        return default
    vmodel = vibe_model_names[model]
    encodings =vibe_file['encodings'].get(vmodel,{})
    
    close = None
    
    for v in encodings.values():
        ie = tryfloat(v.get('params',{}).get('information_extracted',None))
        if close is None or ie is not None and abs(ie - information_extracted) < abs(close - information_extracted):
            close = ie
                
    return close or default
    
def get_closest_encoding(vibe_file,information_extracted,model, default = 1.0):
    if model not in vibe_model_names:
        print("Unknown Model, could not get_closest_encoding")
        return None, default
    vmodel = vibe_model_names[model]
    encodings =vibe_file['encodings'].get(vmodel,{})
    
    close = None
    best = None
    
    for v in encodings.values():
        ie = tryfloat(v.get('params',{}).get('information_extracted',None))
        if close is None or ie is not None and abs(ie - information_extracted) < abs(close - information_extracted):
            close = ie
            best = v
                
    return best.get('encoding', None) if best is not None else None, close

def get_vibe_ie(vibe_file, model, defaultvalue = 1.0):
    if model not in vibe_model_names:
        print("Unknown Model, could not get_vibe_ie")
        return defaultvalue
    vmodel = vibe_model_names[model]
    encodings =vibe_file['encodings'].get(vmodel,{})
    if encodings: 
        for v in encodings.values():
            i = tryfloat(v.get('params',{}).get('information_extracted',None))
            if i is not None: return i
    return defaultvalue
    
def get_vibe_presets(vibe, model, str_def = 0.6, ie_def = 1.0):
    info = vibe.get('importInfo', None)
    if not info: return get_vibe_ie(vibe, model,ie_def),str_def
    str = info.get('strength',str_def)
    ie = info.get('information_extracted', None)
    if ie is None or info.get('model', model) != model: return ie_def, str
    return ie, str

def add_encoding(key, vibe_file, information_extracted = 1.0, model = "nai-diffusion-4-full"):
    if model not in vibe_model_names:
        print("Unknown Model, could not add encoding")
        return False
    vmodel = vibe_model_names[model]
    encodings = vibe_file['encodings']
    params = {'information_extracted':information_extracted}     
    paramkey= f'information_extracted:{information_extracted:.4f}'.rstrip('0').rstrip('.') #Python is FUCKING RETARDED    
    paramkey = hashlib.sha256(paramkey.encode()).hexdigest()
    
    if vmodel in encodings:
        if paramkey in encodings[vmodel]:
            print("Encoding already Exists")
            return False
    else:
        encodings[vmodel] = {}   
    
    encoding = get_vibe_encoding(key,model,vibe_file['image'],params)
    if encoding is None: 
        print ("No Encoding!")
        return False
    encodings[vmodel][paramkey] = {'encoding':encoding, 'params':params }
    return True

def prompt_has_weight(p):
    uo = '('
    ux = ')'
    e=':'
    eidx = None
    inparen=0
    for i in range(len(p)):
        c = p[i]
        if c in [uo]:
            if i>0 and p[i]=='\\': continue
            inparen+=1
        elif c == e:
            eidx = i
        elif c == ux and inparen>0:
            inparen-=1
            if eidx is None: continue
            weight = tryfloat(p[eidx+1:i],None)
            if weight is not None:return True
    return False
    
def prompt_is_nai(p):
    return "{" in p
    
def prompt_to_nai(p, parenthesis_only = False):
    chunks = []
    out = ""
    states = []
    start = 0
    state = None
    do = '['
    dx = ']'
    uo = '('
    ux = ')'
    e=':'    
    
    def addtext(i, end,prefix = "", suffix = ""):
        nonlocal out
        nonlocal state
        nonlocal start
        if state is None:
            s = p[start:i]
        elif state[3] is not None:
            s = state[3] + p[state[0]:i]
        else: s = p[state[0]:i]
        
        s = f'{prefix}{s}{suffix}'
        #print (s)
        if len(states)>0:
            next = states.pop()
            next[3] += s
            next[0] = end
            state = next
        else:
            state = None        
            out+=s
            
        start = end
        
    def adjustments(v):
        if v==1: return 1
        if v<=0: return 25
        if v < 1: v = 1/v
        m = 1
        for i in range(0,25):
            dif = v - m
            m*=1.05
            if v < m and dif <= m - v: return i
        return 25
    
    idx = 0
    while idx < len(p) or (state is not None and idx < 1000 + len(p)):
        if idx < len(p): 
            i = idx
            c = p[i]
        else: 
            c = ux if state[1] == uo else dx
            i = len(p)
        idx+=1        
        if c not in [do,uo,dx,ux,e] or i>0 and p[i-1] == '\\': continue    
        if c in [do,uo]:
            if parenthesis_only and c == do: continue
            if state is None: addtext(i,i+1)
            else:     
                state[3] += p[state[0]:i] 
                state[0] = i+1
                states.append(state)
            state = [i+1,c,None,""]                
        elif state is None: continue        
        elif c == e: state[2] = i
        elif c == dx and not parenthesis_only: addtext(i,i+1,'[[',']]' )
        elif c == ux:
            if state[2] is not None:
                numstart = state[2]+1
                numend = i
                weight = tryfloat(p[state[2]+1:i],None)
                if weight is not None:
                    adj = adjustments(weight)
                    if abs(weight - 1) < 0.025: addtext(state[2],i+1)
                    elif weight < 1: addtext(state[2],i+1,'['*adj ,']'*adj )
                    else: addtext(state[2],i+1,'{'*adj,'}'*adj )
                    continue
            if parenthesis_only: addtext(i,i+1,'(',')')
            else: addtext(i,i+1,'{{','}}')
    if start<len(p): addtext(len(p),len(p))
    if not parenthesis_only: out = out.replace("\\(","(").replace("\\)",")")
    return out

def prompt_to_a1111(p):
    p = re.sub("\\\\\\\\","\\\\",p) #remove escaped slashes
    p = re.sub("(?<!\\\\)([\\(\\)])","\\\\\\1",p) #escape parenthesis
    
    do = '['
    dx = ']'
    uo = '{'
    ux = '}'
    
    stack = [] # type, seqIndex
    seq = [[0,None,len(p),0]] # pIndex,weightType,otherIndex,weightCount    
    def push(i,c):
        if seq[-1][1] is None:
            if seq[-1][0] == i: seq.pop() # Remove Zero Length Sequence
            else: seq[-1][2]=i # Set Sequence End Point
        if c in [dx,ux]:
            o = do if c == dx else uo
            if len(stack) > 0 and stack[-1][0] == o: # if close, check for matching open
                closed = stack.pop()[1]
                seq[closed][2] = len(seq)
                seq.append([i+1,c,closed,1])
            else: c = do if c == ux else uo # No matching open, invert 
        if c in [do,uo]: 
            stack.append([c,len(seq)]) # push weight 
            seq.append([i+1,c,i+1,1])
        if i+1 < len(p): seq.append([i+1,None,len(p),0]) # Begin text sequence
        
    for i in range(len(p)): # build text/weight sequence
        if p[i] not in [do,uo,dx,ux] or i>0 and p[i-1] == '\\': continue
        push(i,p[i])

    for op in reversed(stack): # close open weights
        o = op[0]
        push(len(p), dx if o == do else ux)
    
    for i in range(1,len(seq)): # Combine adjacent weights
        c = seq[i][1]
        if c in [dx,ux] and c == seq[i-1][1] and seq[i-1][3] > 0:
            if seq[i][2] +1 == seq[i-1][2]:
                seq[i][3]+=seq[i-1][3]
                seq[seq[i][2]][3] = seq[i][3]
                seq[i-1][3] = 0
                seq[seq[i-1][2]][3] = 0
            
    for i in range(1,len(seq)): # remove empty weights
        c = seq[i][1]
        if c in [dx,ux] and seq[i][3]>0:
            content = False
            for x in range(seq[i][2]+1,i):
                if seq[x][1] is None and seq[x][0] < seq[x][2]:
                    content=True
                    break
            if not content:
                seq[i][3] = 0
                seq[seq[i][2]][3]=0
        
    def weight(up, cnt):
        weight = 1
        for i in range(cnt):
            if up: weight *= 1.05
            else: weight /= 1.05
        return weight
    
    out = ""
    for s in seq:
        c = s[1]
        o = s[0]
        x = s[2]
        if c is None and x - o > 0: out+=p[o:x]
        if c is not None and s[3] > 0:            
            if c in [do,uo]: out+='('
            if c == dx: out+=f':{weight(False,s[3]):.5g})'
            if c == ux: out+=f':{weight(True,s[3]):.5g})'

    return out

def get_skip_cfg_above_sigma(width,height,model = ''): 
    if model == NAIv45: return 58 * math.pow( width * height / (832 * 1216) , 0.5)
    return 19 * math.pow( width * height / (832 * 1216) , 0.5)
    

def clean_prompt(p):
    if type(p) != str: p=f'{p}'
    return p
    
def AugmentParams(mode, image, width, height, prompt, defry, emotion, seed=-1):
    payload = {"req_type":mode, "width":int(width), "height":int(height)}
    
    if mode in ['colorize', 'emotion']: 
        prompt=clean_prompt(prompt)    
        if mode == 'emotion' and emotion and emotion in augment_emotions:
            prompt = f"{emotion.lower()};;{prompt}"
        payload['prompt'] = prompt
        payload['defry'] = int(defry)
        
    if isinstance(image, Image.Image):
        image_byte_array = BytesIO()
        image.save(image_byte_array, format='PNG')
        image = base64.b64encode(image_byte_array.getvalue()).decode("utf-8")
        
    payload['image'] = image    
    if seed != -1: payload['seed'] = int(seed)    
    
    return payload

def NAIGenParams(prompt, neg, seed, width, height, scale, sampler, steps, noise_schedule, dynamic_thresholding= False, sm= False, sm_dyn= False, cfg_rescale=0,uncond_scale =1,model =NAIv3 ,image = None, noise=None, strength=None ,extra_noise_seed=None, mask = None,qualityToggle=False,ucPreset = 2,overlay = False,legacy_v3_extend = False,reference_image = None, reference_information_extracted = None , reference_strength = None,n_samples = 1,variety = False,skip_cfg_above_sigma = None,deliberate_euler_ancestral_bug=None,prefer_brownian=None, characterPrompts = None, text_tag = None, legacy_uc = False,normalize_reference_strength_multiple = False, color_correct = True, director_reference_images = None, director_reference_descriptions = None, director_reference_secondary_strength_values = 1.0, director_reference_strength_values = 1.0, director_reference_information_extracted = None):

    params = {
        'params_version':3,
        'controlnet_strength':1,
        'legacy':False,        
    }
    
    payload = {'parameters': params}
    
    prompt=clean_prompt(prompt)
    neg=clean_prompt(neg)
    
    if type(uncond_scale) != float and type (uncond_scale) != int: uncond_scale = 1.0
    if type(cfg_rescale) != float and type (cfg_rescale) != int: cfg_rescale = 0.0
    if prompt == "": prompt = " "
    
    if model not in nai_models: model = NAIv45
    
    isV5 = model == NAIv5cp or model == NAIv5 or model == NAIv5m
    isV4 = model == NAIv4cp or model == NAIv4f or model == NAIv45cp or model == NAIv45 or isV5
    isV3plus = model == NAIv3 or model == NAIv3f or isV4
    
    if isV4 and text_tag is None and nai_text_tag in prompt:
        prompt, text_tag = prompt.split(' Text:',1)
        
    if '-medium' in model:
        steps = 14
        neg = ""
        ucPreset = 0
        sampler = "k_euler_ancestral"
        noise_schedule = "karras"        
    
    if "ddim" in sampler.lower():
        sampler = "ddim_v3" if isV3 else "ddim"
    elif sampler.lower() not in NAI_SAMPLERS: sampler = "k_euler"
    
    if "ddim" in sampler.lower() or not isV3plus: 
        noise_schedule=""
    else:
        if noise_schedule.lower() not in noise_schedules: 
            if sampler != "k_dpmpp_2m": noise_schedule = "native" 
            else: noise_schedule = "karras"
            
        if sampler == "k_euler_ancestral" and noise_schedule.lower() != "native":
            deliberate_euler_ancestral_bug = False if deliberate_euler_ancestral_bug is None else deliberate_euler_ancestral_bug
            prefer_brownian = True if prefer_brownian is None else prefer_brownian

        params['noise_schedule'] = noise_schedule
        
        if deliberate_euler_ancestral_bug is not None: params['deliberate_euler_ancestral_bug'] = bool(deliberate_euler_ancestral_bug)
        if prefer_brownian is not None: params['prefer_brownian'] = bool(prefer_brownian)  
    
    if isV3plus: params['cfg_rescale'] = float(cfg_rescale)
    
    skip_cfg_above_sigma = tryfloat(skip_cfg_above_sigma, 0) or None    
    params['skip_cfg_above_sigma'] = get_skip_cfg_above_sigma(width, height,model) if variety and not skip_cfg_above_sigma else skip_cfg_above_sigma

    if qualityToggle:
        tags = qualPresets.get(model, '')
        
        if tags and tags not in prompt:
            if model == NAIv2: prompt = f'{tags}, {prompt}'
            else: prompt = f'{prompt}, {tags}'

    presets = ucPresets.get(model, [])
    
    if not presets:
        ucPreset = 2
    else:
        if isinstance(ucPreset, str) and len(ucPreset) > 1:
            ucPreset= ucPreset.lower()
            if 'heavy' in ucPreset: ucPreset = 0
            elif 'light' in ucPreset: ucPreset = 1
            elif 'human' in ucPreset: ucPreset = len(presets) - 1 if len(presets) > 2 else 0
            elif 'furry' in ucPreset: ucPreset = 2 if len(presets) > 2 else 0
            else: ucPreset = len(presets)
        else: 
            ucPreset = int(ucPreset)
            
        if ucPreset < len(presets): 
            tags = presets[ucPreset]
            if tags not in neg: neg = f'{tags}, {neg}'
        else: ucPreset = len(presets)
    
    if isV4 and text_tag:
        prompt = f'{prompt}{nai_text_tag}{text_tag}'
        
    if isinstance(image, Image.Image):
        image_byte_array = BytesIO()
        image.save(image_byte_array, format='PNG')
        image = base64.b64encode(image_byte_array.getvalue()).decode("utf-8")
    
    if image is not None:    
        action = 'img2img'
        params['image']=image
        strength = tryfloat(strength, 0.5)
        params['strength'] = strength
        params['noise'] = tryfloat(noise, 0.0)
        params['extra_noise_seed'] = int(extra_noise_seed or seed)
        if mask is None: params['color_correct'] = bool(color_correct)
        if isinstance(mask, Image.Image):
            image_byte_array = BytesIO()
            mask.save(image_byte_array, format="PNG")
            mask = base64.b64encode(image_byte_array.getvalue()).decode("utf-8")
        if mask is not None:
            if model != NAIv2: model += "-inpainting"
            params['mask']=mask
            action="infill"
            sm=False
            sm_dyn=False
            if "ddim" in sampler.lower():
                print("DDIM Not supported for Inpainting, switching to Euler")
                sampler = "k_euler"
            params['inpaintImg2ImgStrength'] = strength
        params['img2img'] = { 'strength': strength, 'color_correct': bool(color_correct) }
        #else: overlay = False
    else:
        action = 'generate'
        
    if reference_image is not None and not director_reference_images:
        imgs=[]
        rextracts=[]
        rstrengths= []
        for i in range(len(reference_image)):
            img = reference_image[i]
            if isinstance(img, Image.Image):
                img = B64Image(img)
            if img:
                rextract = reference_information_extracted[i] if reference_information_extracted and len(reference_information_extracted) > i else 1.0
                rstrength = reference_strength[i] if reference_strength and len(reference_strength) > i else 0.6
                imgs.append(img)
                rextracts.append(tryfloat(rextract, 1.0))
                rstrengths.append(tryfloat(rstrength, 0.6))
        if normalize_reference_strength_multiple and sum(abs(n) for n in rstrengths)>1.0:
            total = sum(abs(n) for n in rstrengths)
            rstrengths = [f/total for f in rstrengths]
            
        if imgs is not None: 
            if isV4: params['normalize_reference_strength_multiple'] = bool(normalize_reference_strength_multiple)
            else: params['reference_information_extracted_multiple'] = rextracts
            params['reference_image_multiple']=imgs
            params['reference_strength_multiple']=rstrengths
    if isV4:
        if not characterPrompts or not isinstance(characterPrompts, list): characterPrompts = []
        use_coords = any(['center' in c for c in characterPrompts])
        cps = []
        ccp = []
        ccn = []
        v4p = {'caption':{'base_caption': prompt, 'char_captions': ccp}, 'use_coords':use_coords, 'use_order':True}
        v4n = {'caption':{'base_caption': neg, 'char_captions': ccn}, 'legacy_uc': bool(legacy_uc)}
        for cp in characterPrompts:
            if not isinstance(cp, dict): continue
            if 'center' not in cp: cp['center'] = {'x':0.5,'y':0.5}
            ccp.append({'char_caption': cp.get('prompt',""), 'centers':[cp['center']]})
            ccn.append({'char_caption': cp.get('uc',""), 'centers':[cp['center']]})
            cps.append(cp)
        params.update(characterPrompts= cps,v4_prompt= v4p,v4_negative_prompt=v4n,use_coords= bool(use_coords))
        params['legacy_uc'] = bool(legacy_uc)
        

        if director_reference_images:
            # if not isinstance(director_reference_images, list): director_reference_images = [director_reference_images]
            # if not isinstance(director_reference_secondary_strength_values, list): director_reference_secondary_strength_values = [director_reference_secondary_strength_values] * len(director_reference_images)
            # if not isinstance(director_reference_strength_values, list): director_reference_strength_values = [director_reference_strength_values] * len(director_reference_images)
            # if not isinstance(director_reference_descriptions, list): director_reference_descriptions = [director_reference_descriptions] * len(director_reference_images)
            
            params['director_reference_descriptions'] = []
            
            for i in range(len(director_reference_descriptions)):
                # params['director_reference_descriptions'].append({'caption':{'base_caption': director_reference_descriptions[i],'char_captions':ccp }, 'legacy_uc':False })
                params['director_reference_descriptions'].append({'caption':{'base_caption': director_reference_descriptions[i],'char_captions':[] }, 'legacy_uc':False })
                
            
            # params['director_reference_descriptions'] = [{'caption':{'base_caption': "character&style" if director_reference_style else "character",'char_captions':ccp }, 'legacy_uc':False }] * len(director_reference_images)
            
            params['director_reference_images'] = [ B64Image(ir) if isinstance(ir, Image.Image) else ir for ir in director_reference_images]
           
            params['director_reference_information_extracted'] = [1] * len(director_reference_images)
            params['director_reference_secondary_strength_values'] = [1.0 - (f or 1.0) for f in director_reference_secondary_strength_values]
            params['director_reference_strength_values'] = director_reference_strength_values
            
            if 'reference_image_multiple' in params: params.pop('reference_image_multiple')
            if 'reference_strength_multiple' in params: params.pop('reference_strength_multiple')
            
    params['negative_prompt'] = neg
    params['legacy_v3_extend'] = legacy_v3_extend
    params['scale'] = float(scale)
    params['add_original_image'] = bool(overlay)
    params['dynamic_thresholding'] = bool(dynamic_thresholding)
    
    payload.update(input=prompt, action=action, model=model)    
    params.update(sampler=sampler, n_samples=n_samples, seed=seed, width=width, height=height, steps=steps, ucPreset=ucPreset, qualityToggle=qualityToggle)    
    
    if not isV4:
        params['sm'] = sm
        params['sm_dyn'] = sm_dyn
    else: 
        params['autoSmea'] = sm
        
    return payload
    
def B64Image(img):
    image_byte_array = BytesIO()
    img.save(image_byte_array, format='PNG')
    return base64.b64encode(image_byte_array.getvalue()).decode("utf-8")

    
    
def GrayLevels(image, inlo = 0, inhi = 255, mid = 128, outlo = 0, outhi = 255):
    from PIL import Image,ImageMath
    inlo,inhi,mid,outlo,outhi = tryfloat(inlo,0),tryfloat(inhi,255),tryfloat(mid,128),tryfloat(outlo,0),tryfloat(outhi,255)
    # print(inlo,inhi,mid,outlo,outhi)
    image = image.convert("L")
    gamma = None
    if mid < 127:
        gamma = 1 / min(1 + ( 9 * ( 1 - mid/255 * 2 ) ), 9.99 )
    elif mid > 128:
        gamma = 1 / max( 1 - (( mid/255 * 2 ) - 1) , 0.01 )
    if inlo>0 or inhi < 255:
        image = ImageMath.eval( f'int((((float(x)/255)-{inlo/255})/({inhi/255}-{inlo/255}))*255)' ,x = image)
    if gamma is not None:
        image = ImageMath.eval( f'int((((float(x)/255) ** {gamma}))*255)' ,x = image)
    if outlo>0 or outhi < 255:
        image = ImageMath.eval( f'int(((float(x)/255)*{outhi/255-outlo/255}+{outlo/255})*255)' ,x = image)
    return image.convert("RGB")

# Following based on https://github.com/AUTOMATIC1111/stable-diffusion-webui/blob/master/modules/prompt_parser.py
# License https://github.com/AUTOMATIC1111/stable-diffusion-webui?tab=AGPL-3.0-1-ov-file#readme

re_attention = re.compile(r"""
\\\(|
\\\)|
\\\[|
\\]|
\\\\|
\\|
\(|
\[|
:\s*([+-]?[.\d]+)\s*\)|
\)|
]|
[^\\()\[\]:]+|
:
""", re.X)

def parse_prompt_attention(text, weights_only = True):
    res = []
    round_brackets = []
    square_brackets = []

    round_bracket_multiplier = 1.1
    square_bracket_multiplier = 1 / 1.1

    def multiply_range(start_position, multiplier):
        for p in range(start_position, len(res)):
            res[p][1] *= multiplier
            
    def apply_range(start_position, open, close, multiplier):
        if not weights_only:
            multiply_range(start_position, multiplier)
        else:
            res[start_position][0] = open + res[start_position][0]
            res[-1][0] = res[-1][0] + close

    for m in re_attention.finditer(text):
        text = m.group(0)
        weight = m.group(1)

        if text.startswith('\\'):
            res.append([text[1:], 1.0])
        elif text == '(':
            round_brackets.append(len(res))
        elif text == '[':
            square_brackets.append(len(res))
        elif weight is not None and round_brackets:
            if tryfloat(weight) is not None: multiply_range(round_brackets.pop(), float(weight))
            else: apply_range(round_brackets.pop(), '(',text, round_bracket_multiplier)
        elif text == ')' and round_brackets:
            apply_range(round_brackets.pop(), '(',')', round_bracket_multiplier)
        elif text == ']' and square_brackets:
            apply_range(square_brackets.pop(), '[',']', square_bracket_multiplier)
        else:
            res.append([text, 1.0])
            
    for pos in round_brackets:        
        apply_range(pos, '(',')', round_bracket_multiplier)

    for pos in square_brackets:
        apply_range(pos, '[',']', square_bracket_multiplier)

    if len(res) == 0:
        res = [["", 1.0]]
    # merge runs of identical weights
    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1
    return res    
    
#(?:(?<=\s)|^)([+-]?[.\d]+)::|
re_nattention = re.compile(r"""
(-?\d*\.?\d*)::|
{|
}|
\[|
\]|
::|
[^:\[\]{}\d\.-]+|
\d+|
\.|
\-|
:
""", re.X)
def parse_prompt_nattention(text):
    res = []
    multiplier = 1.05    
    cur_weight = 1.0 
    weight_set = False
    for m in re_nattention.finditer(text):
        text = m.group(0)
        weight = m.group(1)
        
        if text == '{' or text == ']':
            cur_weight *= multiplier
        elif text == '[' or text == '}':
            cur_weight /= multiplier
        elif text == '::':
            cur_weight = 1.0
        elif weight:
            cur_weight = tryfloat(weight,0.0)
        else:
            if weight_set and res and res[-1][1]==cur_weight:
                # If weight was set, but not modified, insert spaces so merging weights doesn't change meaning.
                if re.search(r'^[^\s\,]',text) and re.search(r'[^\s\,]+$',res[-1][0]):
                    text = ' ' + text                
            res.append([text, cur_weight])
            weight_set=False
            continue
        weight_set=True
        
    if len(res) == 0:
        res = [["", 1.0]]

    # merge runs of identical weights
    i = 0
    while i + 1 < len(res):
        if res[i][1] == res[i + 1][1]:
            res[i][0] += res[i + 1][0]
            res.pop(i + 1)
        else:
            i += 1
    return res

def sd_to_nai_v4(s):
    ws = parse_prompt_attention(s)
    txt = ''
    open = False
    for s,w in ws:
        w=f'{w:.5f}'.rstrip('0').rstrip('.')       
        if txt or w != '1':
            if w == '1': w = ''
            open = w != ''
            #Insert space if concatenation changes weight
            sep = ' ' if re.search(r'-?\d*\.?\d*$',txt+w).group(0)!=w else ''
            txt = f'{txt}{sep}{w}::{s}'
        else: txt += s
    if open: txt += '::'
    return txt
    
def nai_v4_to_sd(s):
    ws = parse_prompt_nattention(s)    
    txt = ''
    for s,w in ws:
        w=f'{w:.5f}'.rstrip('0').rstrip('.')
        txt += s if w=='1' else f'({s}:{w})'
    return txt

def shorten(o, stub = None, maxlen = 3000):
    if isinstance(o, dict): 
        o = o.copy()
        for k in o.keys():
            o[k] = shorten(o[k], stub, maxlen)
    elif isinstance(o, list): 
        o = [shorten(x, stub, maxlen) for x in o]
    elif isinstance(o, str) and len(o) > maxlen: 
        return o[:stub] + '...' if stub is not None else ""
    elif isinstance(o, bytes) and len(o) > maxlen: 
        return o[:stub] + b'...' if stub is not None else b""
    return o