# Preprocesamiento — políticas v1

Tres tratamientos fijos del mismo campo text; las salidas se relacionan por fragment_id y split. No se procesan títulos ni autores como características. No se entrenaron vectorizadores ni modelos; spaCy es un recurso lingüístico preentrenado fijo. Se aplicaron políticas idénticas a todos los splits. Los ejemplos de inspección usan solo train y frases sintéticas; no se usaron resultados de test para decidir políticas.

| Política | Transformaciones |
|---|---|
| N0 | Solo tokenizador de spaCy; se conservan mayúsculas, puntuación, acentos y formas flexionadas. Se omiten tokens de espacio y se serializan con espacios. |
| N1 | Unicode NFC, regularización de espacios/controles, separación de rayas de diálogo; tokenización, minúsculas, retirada de puntuación/símbolos sin caracteres alfanuméricos y stopwords españolas. Se protegen no, ni, nunca, jamás, sin y tampoco. No se lematiza. |
| N2 | Preparación de texto igual a fase I; POS y lemas en minúsculas; se excluyen DET, ADP, CCONJ, SCONJ, PRON, puntuación y SYM, y formas sin caracteres alfanuméricos. No usa la lista de stopwords. Replica la política lingüística de fase I. |

## Negación y vocabulario literario
N1 conserva explícitamente seis marcadores de negación para evitar borrarlos por stopwords. N2 puede retirar ni (conjunción) y sin (preposición), y su conservación de otros términos depende del etiquetado; no debe afirmarse que conserva toda la negación. Se mantiene esta política como comparación heredada, sin modificar sus reglas tras ver test.

N0 conserva formas literarias y nombres originales; N1 conserva formas flexionadas en minúsculas; N2 reúne flexiones mediante lemas, pero puede introducir errores en arcaísmos, nombres y usos literarios. Ninguna política comprende por sí sola ironía, metáfora ni el alcance de la negación. No se eliminan tildes ni se aplica stemming.

## Documentos vacíos
Conservar las 300 filas por configuración, IDs y splits; marcar n_tokens=0/is_empty=1 sin inventar un token de relleno. Los futuros vectorizadores pueden producir nuevos ceros por vocabulario o umbrales: deberán registrarse y tratarse de forma explícita por algoritmo, sin cambiar las particiones. Los resúmenes de esta fase son descriptivos, no selección por desempeño.

## Integración futura
Usar Preprocesador.tokens(text, configuración) como tokenizador o Preprocesador como preprocesador, preservando los tokens sin un segundo filtrado implícito. En particular, N0 necesita conservar puntuación y mayúsculas en el vectorizador para ser una línea base fiel. No ajustar vocabulario, IDF, SVD ni hiperparámetros con dev/test.

Versiones, recursos exactos de stopwords y huellas: config/preprocesamiento.json. Ejecución: usar Python con spaCy 3.8.16 y es_core_news_sm 3.8.0 y ejecutar scripts/03_preprocesar.py. El entorno existente de fase I se utilizó como intérprete sin modificar sus archivos; el entorno independiente de fase II se preparará con las dependencias de modelado.

## Ejemplos inspeccionados

### sintetico_negaciones

Original: No quiso partir, ni hablar; nunca regresó, jamás escribió y tampoco vivió sin recuerdos.

N0: No quiso partir , ni hablar ; nunca regresó , jamás escribió y tampoco vivió sin recuerdos .

N1: no quiso ni hablar nunca regresó jamás escribió tampoco vivió sin recuerdos

N2: no querer partir hablar nunca regresar jamás escribir tampoco vivir recuerdo

### sintetico_literario

Original: —¡Oh, caballero! Las doncellas soñaban con el crepúsculo y los recuerdos del alma.

N0: — ¡ Oh , caballero ! Las doncellas soñaban con el crepúsculo y los recuerdos del alma .

N1: oh caballero doncellas soñaban crepúsculo recuerdos alma

N2: oh caballero doncella soñar crepúsculo recuerdo alma

### sintetico_vacio

Original: ¡...!

N0: ¡ ... !

N1: [VACÍO]

N2: [VACÍO]

### sintetico_stopwords

Original: el la de y

N0: el la de y

N1: [VACÍO]

N2: [VACÍO]

### F0001

Original: —No hay excursión al faro, James —dijo, mientras estaba junto a la ventana, con torpeza, aunque intentando, por deferencia a la señora Ramsay, suavizar su voz hasta lograr algún remedo de cordialidad.

Odioso hombrecillo, pensó la señora Ramsay, ¿por qué seguir diciéndolo?

III

—Quizá mañana te despiertes y encuentres el sol brillando y los pájaros cantando —dijo ella con ternura, acariciando el pelo del niño, pues su marido, con su amarga frase de que no haría buen tiempo, le había quebrado los ánimos, podía verlo. Ir al faro era para él una pasión, lo veía, y luego, como si su marido no hub

N0: — No hay excursión al faro , James — dijo , mientras estaba junto a la ventana , con torpeza , aunque intentando , por deferencia a la señora Ramsay , suavizar su voz hasta lograr algún remedo de cordialidad . Odioso hombrecillo , pensó la señora Ramsay , ¿ por qué seguir diciéndolo ? III — Quizá mañana te despiertes y encuentres el sol brillando y los pájaros cantando — dijo ella con ternura , acariciando el pelo del niño , pues su marido , con su amarga frase de que no haría buen tiempo , le había quebrado los ánimos , podía verlo . Ir al faro era para él una pasión , lo veía , y luego , como si su marido no hub

N1: no excursión faro james ventana torpeza intentando deferencia señora ramsay suavizar voz lograr remedo cordialidad odioso hombrecillo pensó señora ramsay seguir diciéndolo iii mañana despiertes encuentres sol brillando pájaros cantando ternura acariciando pelo niño marido amarga frase no haría tiempo quebrado ánimos podía verlo faro pasión veía marido no hub

N2: no haber excursión faro james decir estar junto ventana torpeza intentar deferencia señora ramsay suavizar voz lograr remedo cordialidad odioso hombrecillo pensar señora ramsay seguir diciéndolo iii quizá mañana despiert encuentr sol brillar pájaro cantar decir ternura acariciar pelo niño marido amargo frase no hacer buen tiempo haber quebrar ánimo poder ver él ir faro ser pasión ver luego marido no hub

### F0002

Original: Le habría dado por llorar. ¡Era malo, era malo, era infinitamente malo! Podría haberlo hecho de otra manera, desde luego; el color podría haberse diluido y desvaído; las formas, eterealizadas; así lo habría visto Paunceforte. Pero ella no lo veía así. Ella veía el color ardiendo sobre una estructura de acero; la luz del ala de una mariposa posada sobre los arcos de una catedral. De todo eso solo quedaban unas pocas marcas al azar garabateadas en el lienzo. Y nunca se vería; nunca se colgaría siquiera; y allí estaba el señor Tansley susurrándole al oído: «Las mujeres no saben pintar, las mujere

N0: Le habría dado por llorar . ¡ Era malo , era malo , era infinitamente malo ! Podría haberlo hecho de otra manera , desde luego ; el color podría haberse diluido y desvaído ; las formas , eterealizadas ; así lo habría visto Paunceforte . Pero ella no lo veía así . Ella veía el color ardiendo sobre una estructura de acero ; la luz del ala de una mariposa posada sobre los arcos de una catedral . De todo eso solo quedaban unas pocas marcas al azar garabateadas en el lienzo . Y nunca se vería ; nunca se colgaría siquiera ; y allí estaba el señor Tansley susurrándole al oído : « Las mujeres no saben pintar , las mujere

N1: habría llorar malo malo infinitamente malo haberlo color haberse diluido desvaído formas eterealizadas habría visto paunceforte no veía veía color ardiendo estructura acero luz ala mariposa posada arcos catedral quedaban marcas azar garabateadas lienzo nunca vería nunca colgaría siquiera señor tansley susurrándole oído mujeres no pintar mujere

N2: haber dar llorar ser malo ser malo ser infinitamente malo poder haber él hacer manera desde luego color poder haber él diluir desvaído forma eterealizada así haber ver paunceforte no ver así ver color arder estructura acero luz ala maripós posada arco catedral solo quedar marca azar garabateada lienzo nunca ver nunca colgar siquiera allí estar señor tansley susurrándolar oído mujer no saber pintar mujere

### F0003

Original: No, pensó, reuniendo algunas de las imágenes que había recortado —un frigorífico, una cortadora de césped, un caballero en traje de noche—: los niños nunca olvidan. Por eso era tan importante lo que uno decía y lo que uno hacía, y era un alivio cuando se iban a la cama. Pues ahora no necesitaba pensar en nadie. Podía ser ella misma, sola. Y eso era lo que ahora sentía a menudo necesitar: pensar; bueno, ni siquiera pensar. Estar en silencio; estar sola. Todo el ser y el hacer, expansivo, reluciente, vocal, se evaporaba; y uno se recogía, con una sensación de solemnidad, para ser uno mismo, un n

N0: No , pensó , reuniendo algunas de las imágenes que había recortado — un frigorífico , una cortadora de césped , un caballero en traje de noche — : los niños nunca olvidan . Por eso era tan importante lo que uno decía y lo que uno hacía , y era un alivio cuando se iban a la cama . Pues ahora no necesitaba pensar en nadie . Podía ser ella misma , sola . Y eso era lo que ahora sentía a menudo necesitar : pensar ; bueno , ni siquiera pensar . Estar en silencio ; estar sola . Todo el ser y el hacer , expansivo , reluciente , vocal , se evaporaba ; y uno se recogía , con una sensación de solemnidad , para ser uno mismo , un n

N1: no pensó reuniendo imágenes recortado frigorífico cortadora césped caballero traje noche niños nunca olvidan importante decía hacía alivio iban cama no necesitaba pensar podía sentía necesitar pensar ni siquiera pensar silencio expansivo reluciente vocal evaporaba recogía sensación solemnidad n

N2: no pensar reunir imagen haber recortar frigorífico cortadora césped caballero traje noche niño nunca olvidar ser tanto importante decir hacer ser alivio ir cama ahora no necesitar pensar poder ser mismo solo ser ahora sentir menudo necesitar pensar bueno siquiera pensar estar silencio estar solo ser hacer expansivo reluciente vocal evaporar recogiar sensación solemnidad ser mismo n
