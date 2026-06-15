import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Properties;

import edu.stanford.nlp.ie.util.RelationTriple;
import edu.stanford.nlp.ling.CoreAnnotations;
import edu.stanford.nlp.naturalli.NaturalLogicAnnotations;
import edu.stanford.nlp.pipeline.Annotation;
import edu.stanford.nlp.pipeline.StanfordCoreNLP;
import edu.stanford.nlp.util.CoreMap;

public final class StanLyricOpenIE {
    private static final int DOCUMENT_BATCH_SIZE = 50;

    private StanLyricOpenIE() {}

    private static String cleanField(String value) {
        return value == null ? "" : value.replace('\t', ' ').replace('\n', ' ').trim();
    }

    private static int writeTriples(
        BufferedWriter writer,
        String sentenceId,
        CoreMap sentence
    ) throws Exception {
        Collection<RelationTriple> triples = sentence.get(
            NaturalLogicAnnotations.RelationTriplesAnnotation.class
        );
        if (triples == null) {
            return 0;
        }
        int extracted = 0;
        for (RelationTriple triple : triples) {
            extracted += 1;
            writer.write(cleanField(sentenceId));
            writer.write('\t');
            writer.write(Double.toString(triple.confidence));
            writer.write('\t');
            writer.write(cleanField(triple.subjectGloss()));
            writer.write('\t');
            writer.write(cleanField(triple.relationGloss()));
            writer.write('\t');
            writer.write(cleanField(triple.objectGloss()));
            writer.write('\t');
            writer.write(cleanField(triple.subjectLemmaGloss()));
            writer.write('\t');
            writer.write(cleanField(triple.relationLemmaGloss()));
            writer.write('\t');
            writer.write(cleanField(triple.objectLemmaGloss()));
            writer.write('\n');
        }
        return extracted;
    }

    private static int processBatch(
        StanfordCoreNLP pipeline,
        BufferedWriter writer,
        List<String> sentenceIds,
        List<String> sentenceTexts
    ) throws Exception {
        Annotation document = new Annotation(String.join("\n", sentenceTexts));
        pipeline.annotate(document);
        List<CoreMap> sentences = document.get(CoreAnnotations.SentencesAnnotation.class);
        if (sentences.size() != sentenceIds.size()) {
            throw new IllegalStateException(
                "Expected " + sentenceIds.size() + " sentences but CoreNLP returned "
                + sentences.size()
            );
        }
        int extracted = 0;
        for (int index = 0; index < sentences.size(); index++) {
            extracted += writeTriples(writer, sentenceIds.get(index), sentences.get(index));
        }
        return extracted;
    }

    private static int processWithFallback(
        StanfordCoreNLP pipeline,
        BufferedWriter writer,
        BufferedWriter errorWriter,
        List<String> sentenceIds,
        List<String> sentenceTexts
    ) throws Exception {
        try {
            return processBatch(pipeline, writer, sentenceIds, sentenceTexts);
        } catch (RuntimeException | OutOfMemoryError exception) {
            System.err.println(
                "Batch annotation failed; retrying passages individually: "
                + exception.getMessage()
            );
            System.gc();
            int extracted = 0;
            for (int index = 0; index < sentenceIds.size(); index++) {
                try {
                    extracted += processBatch(
                        pipeline,
                        writer,
                        List.of(sentenceIds.get(index)),
                        List.of(sentenceTexts.get(index))
                    );
                } catch (RuntimeException | OutOfMemoryError rowException) {
                    System.err.println(
                        "OpenIE failed for " + sentenceIds.get(index) + ": "
                        + rowException.getMessage()
                    );
                    errorWriter.write(cleanField(sentenceIds.get(index)));
                    errorWriter.write('\t');
                    errorWriter.write(rowException.getClass().getSimpleName());
                    errorWriter.write('\t');
                    errorWriter.write(cleanField(rowException.getMessage()));
                    errorWriter.write('\n');
                    errorWriter.flush();
                    System.gc();
                }
            }
            return extracted;
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            System.err.println(
                "Usage: StanLyricOpenIE INPUT_TSV OUTPUT_TSV [ERROR_TSV]"
            );
            System.exit(2);
        }

        Properties props = new Properties();
        props.setProperty("annotators", "tokenize,ssplit,pos,lemma,depparse,natlog,openie");
        props.setProperty("ssplit.eolonly", "true");
        props.setProperty("openie.resolve_coref", "false");
        props.setProperty("openie.triple.strict", "true");
        props.setProperty("openie.max_entailments_per_clause", "500");
        StanfordCoreNLP pipeline = new StanfordCoreNLP(props);

        Path inputPath = Path.of(args[0]);
        Path outputPath = Path.of(args[1]);
        Path errorPath = args.length == 3
            ? Path.of(args[2])
            : Path.of(args[1] + ".errors.tsv");
        try (
            BufferedReader reader = Files.newBufferedReader(inputPath, StandardCharsets.UTF_8);
            BufferedWriter writer = Files.newBufferedWriter(outputPath, StandardCharsets.UTF_8);
            BufferedWriter errorWriter = Files.newBufferedWriter(
                errorPath,
                StandardCharsets.UTF_8
            )
        ) {
            writer.write(
                "sentence_id\tconfidence\tsubject\trelation\tobject"
                + "\tsubject_lemma\trelation_lemma\tobject_lemma\n"
            );
            errorWriter.write("sentence_id\terror_type\tmessage\n");
            String line;
            int processed = 0;
            int extracted = 0;
            long startedAt = System.nanoTime();
            List<String> sentenceIds = new ArrayList<>(DOCUMENT_BATCH_SIZE);
            List<String> sentenceTexts = new ArrayList<>(DOCUMENT_BATCH_SIZE);
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                String[] fields = line.split("\t", 2);
                if (fields.length != 2) {
                    System.err.println("Skipping malformed input row: " + line);
                    continue;
                }

                sentenceIds.add(fields[0]);
                sentenceTexts.add(fields[1]);
                if (sentenceIds.size() < DOCUMENT_BATCH_SIZE) {
                    continue;
                }
                extracted += processWithFallback(
                    pipeline,
                    writer,
                    errorWriter,
                    sentenceIds,
                    sentenceTexts
                );
                processed += sentenceIds.size();
                sentenceIds.clear();
                sentenceTexts.clear();
                if (processed % 1000 == 0) {
                    double elapsedSeconds = (System.nanoTime() - startedAt) / 1_000_000_000.0;
                    System.err.printf(
                        "Processed %,d sentences and %,d triples in %.1fs%n",
                        processed,
                        extracted,
                        elapsedSeconds
                    );
                }
            }
            if (!sentenceIds.isEmpty()) {
                extracted += processWithFallback(
                    pipeline,
                    writer,
                    errorWriter,
                    sentenceIds,
                    sentenceTexts
                );
                processed += sentenceIds.size();
            }
            double elapsedSeconds = (System.nanoTime() - startedAt) / 1_000_000_000.0;
            System.err.printf(
                "Completed %,d sentences and %,d triples in %.1fs%n",
                processed,
                extracted,
                elapsedSeconds
            );
        }
    }
}
