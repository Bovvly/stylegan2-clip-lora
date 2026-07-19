Начал с бейзлайна. Разморозил последние слои StyleGAN, дообучил Clip-лоссом.
Для эффективного обучения необходимо размораживать слои. При этом для разных доменов - разные слои. Я подумал, что хорошо было бы разморозить все слои, но тогда это будет очень долго. 
До этого я работал с NLP и решил применить практику с LoRA. Посмотрел структуру StyleGAN, определил ключевые слои, влияющие на стиль и навесил на них LoRA адаптеры.
Это сработало на простых доменах.
Я взялся за сложные домены, где необходимо было сделать больше, чем просто перекрасить текстуру. Ярким примером, бенчмарком буквально, стал майнкрафт домен. 

Я понял, что для разных доменов мне нужно делать разные размеры LoRA адаптеров для разных слоёв. Допустим для слома геометрии необходимо увеличивать кол-во параметров на ранних слоях. Для текстур достаточно поздних слоев. 

У меня так и не получилось до конца победить домен майнкрафта, однако в доменах гоблинов, зомби, винкс, аниме удалось добиться хороших успехов.

Глобально я выделил 3 уровня задач:
1. Геометрия
2. Текстуры / материалы
3. Ретушь / Легкий стиль
Для каждого уровня задач собрал пресет для LoRA адаптеров, с распределением параметров по слоям, доп-функциям и скоростью обучения.

Отдельной проблемой были адверсариал шумы, которые возникали из-за того, что StyleGAN взламывал клип-лосс микротекстурной шумной сеткой.
Эту проблему я фиксил добавлением негативных промптов и увеличением параметров.
Разблокировкой более глубоких слоёв, чтобы нейросеть могла честными путями повышать скор. 

Были эксперименты с использованием ансамбля из нескольких клип-моделей и усреднением лосса на гоблин-домене для устранения артефактов. В целом, это неплохо сработало (sources/hoblins_1clip_0700.png) vs (sources/hoblins_1clip_0700.png)
Промпт:
target_prompt="a highly detailed dark fantasy portrait of a sinister goblin head, Dungeons and Dragons concept art, intricate details, pointy ears, wrinkled green skin, glowing yellow eyes, dramatic lighting",
negative_prompt="3D, CGI, cartoon, anime, 2D vector, flat colors, blurry, photorealistic, photography, cute, clean skin, symmetrical angelic features, modern clothing",
preset_type="geometry_shift"

Но мне не понравился стиль, в который это сводилось. Слишком прилизанный. Поэтому я вернулся к исходному, хоть и с артефактами. С артефактами можно бороться промптами, избегая фатальных выражений (это можно понять разве что эмпирически, когда обучаешь несколько раз на один и тот же домен, хотя думаю можно написать идеальный генератор промптов). 

Также на примере генерации в домене фотореалистичных фей винкс можем увидеть разницу между поверхностным легким генерированием в режиме текстурирования и режиме изменения геометрии.

Промпт для режима текстурирования:
target_prompt="a highly detailed photorealistic portrait of a beautiful Winx Club fairy, gorgeous feminine face, flawless youthful skin, delicate pointy ears, vibrant glowing hair, sparkling magical eyes, iridescent ethereal makeup, macro photography, cinematic lighting, 8k resolution, hyperrealistic, Vogue magazine cover",
negative_prompt="cartoon, anime, 2D vector, flat colors, drawing, painting, illustration, 3D, CGI, blurry, wrinkled skin, ugly, deformed, dull colors, dark fantasy, sinister, morbid"

Как видите, использование сложного режима для простой задаче ведёт к сильному ухудшению качества, т.к у модели больше возможностей для изменения весов в неправильную сторону, а время обучения также ограничено. Очень просто свернуть не туда и не вернуться.

Также сравним со сложной геометрией при генерации под 2д фей винкс.
Промпт:
target_prompt=(
    "a face in the Winx Club 2D animated series art style, "
    "clean cel shading, bold dark outlines, flat saturated colors, "
    "large glossy almond-shaped eyes with bold lashes, small pointed nose, "
    "smooth flawless skin, soft rounded jaw, glossy lips, "
    "sleek anime-influenced proportions"
),
negative_prompt=(
    "photorealistic, 3D, CGI, realistic human face, photography, "
    "realistic skin texture, detailed pores, volumetric lighting, hyperrealistic, "
    "glasses, tiny figures inside eyes, miniature characters, fairies in the eyes, "
    "small wings, emblem in eyes, detailed eye reflections, busy cluttered eyes"
)

В 2Д домене проблемы нет, т.к чтобы перерисовать картинку в мультяшный стиль нужно сильно сломать геометрию исходного лица. 

В ходе генерации последнего домена я заметил, что идёт обезличивание в Блум. Я поднял параметр идентичности и убрал из промпта упоминание винкс как франшизы, потому что она прочно связана в CLIP с Блум.

Также я понял, что  для разных доменов стоит делать разные пресеты настроек, а дефолтные 3 оставить на всякий случай.